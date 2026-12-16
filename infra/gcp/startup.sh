#!/bin/bash
# Runs as root at every boot of the batch machine (Compute Engine start-up script).
#
# It works through the tasks named in the instance metadata, copies the results and its own
# log to the bucket, and turns the machine off. Every task can be repeated, so a boot after
# an interruption simply runs the same script again: what is finished is found on the disk
# and skipped. Nobody logs in; what happens here is read from the serial console and from
# the log in the bucket.
set -uo pipefail
export HOME=/root

# Where the instance metadata is read from, and where everything is kept. Both can be set
# from outside so that the script can be run against stand-ins (tests/test_startup_script.py).
METADATA_URL=${DSM_METADATA_URL:-http://metadata.google.internal/computeMetadata/v1/instance/attributes}
WORK=${DSM_WORK:-/var/lib/dsm}

METADATA_OK=true
meta() {
  # The value of one metadata key. A key that is not set gives an empty value; a server
  # that does not answer is something else, and is remembered: a machine that cannot learn
  # what it was asked to do must not sit there billing.
  local code
  for _ in 1 2 3 4 5; do
    code=$(curl -s -m 10 -o "$WORK/.meta" -w '%{http_code}' -H 'Metadata-Flavor: Google' \
      "$METADATA_URL/$1") || code=000
    case "$code" in
    200)
      cat "$WORK/.meta"
      return 0
      ;;
    404) return 0 ;;
    esac
    sleep 2
  done
  METADATA_OK=false
}

BOOT=$(date -u +%Y%m%dT%H%M%SZ)
LOG=$WORK/logs/boot-$BOOT.log
# The containers run as this unprivileged user, so the directories they write belong to it.
RUN_AS=10001:10001
mkdir -p "$WORK"/{logs,data/raw/bdd100k,artifacts/bdd100k,artifacts/embeddings,artifacts/bench_cloud,mlruns}
exec > >(tee -a "$LOG") 2>&1

# meta runs in this shell, not in a subshell, so that a failed lookup is remembered.
read_meta() {
  meta "$2" >"$WORK/.value"
  printf -v "$1" '%s' "$(cat "$WORK/.value")"
}
read_meta BUCKET dsm-bucket
read_meta REGISTRY dsm-registry
read_meta TASKS dsm-tasks
read_meta PIPELINE_IMAGE dsm-pipeline-image
read_meta BENCH_IMAGE dsm-bench-image
read_meta ROLES dsm-roles
read_meta WORKERS dsm-workers
read_meta POWER_OFF dsm-power-off
read_meta MAX_MINUTES dsm-max-minutes
rm -f "$WORK/.meta" "$WORK/.value"
# The machine stays on only if it was told to in so many words. Anything else, a lookup
# that failed included, ends with the machine off.
[ "$METADATA_OK" = true ] && [ "$POWER_OFF" = "false" ] || POWER_OFF=true
case "$MAX_MINUTES" in '' | *[!0-9]*) MAX_MINUTES=360 ;; esac

say() { echo "[$(date -u +%H:%M:%S)] $*"; }

upload() {
  # upload <what the copy is called> <gcloud storage arguments...>; three tries.
  local what=$1
  shift
  for attempt in 1 2 3; do
    gcloud storage "$@" && return 0
    say "copying $what to the bucket failed (attempt $attempt)"
    sleep $((attempt * 10))
  done
  return 1
}

save_outputs() {
  # Whatever is finished goes to the bucket, also after a failure: the stores of the roles
  # that were completed and the record of the attempts are otherwise only on a disk that
  # is deleted with the machine. Nothing is removed from the bucket by this.
  [ -n "$BUCKET" ] || return 1
  local failed=0
  if [ -n "$(ls -A "$WORK/artifacts/embeddings")" ]; then
    upload "the embeddings" rsync --recursive \
      "$WORK/artifacts/embeddings" "gs://$BUCKET/output/embeddings" || failed=1
  fi
  if [ -n "$(ls -A "$WORK/artifacts/bench_cloud")" ]; then
    upload "the measurement" rsync --recursive --exclude '.*\.lock$|.*/models/.*' \
      "$WORK/artifacts/bench_cloud" "gs://$BUCKET/output/bench_cloud" || failed=1
  fi
  return $failed
}

finish() {
  local status=$1
  save_outputs || {
    say "not every result reached the bucket"
    [ "$status" -eq 0 ] && status=1
  }
  say "tasks '$TASKS' ended with status $status"
  # One status file per boot: a boot that failed and a later one that succeeded both stay
  # readable, and neither is taken for the other.
  if [ "$status" -eq 0 ]; then echo "done"; else echo "failed $status"; fi >"$WORK/logs/boot-$BOOT.status"
  sync
  [ -n "$BUCKET" ] && upload "the logs" cp "$WORK"/logs/boot-"$BOOT".* "gs://$BUCKET/output/logs/"
  if [ "$POWER_OFF" = "true" ]; then
    say "powering off"
    shutdown -h now
  fi
  exit "$status"
}

run_in() {
  # run_in <image> <extra docker options...> -- <arguments of python>
  local image=$1
  shift
  local options=()
  while [ "$1" != "--" ]; do
    options+=("$1")
    shift
  done
  shift
  docker run --rm --gpus all --shm-size=8g --user "$RUN_AS" \
    -v "$WORK/data:/app/data" \
    -v "$WORK/artifacts:/app/artifacts" \
    -v "$WORK/mlruns:/app/mlruns" \
    "${options[@]}" "$image" "$@"
}

hold_upgrades() {
  # The distribution upgrades itself in the background, a few minutes after a boot. In
  # the first full run that upgrade restarted containerd and reloaded systemd while the
  # job ran; the container kept running but lost the GPU, and the next process in it
  # found no CUDA device. This machine lives for one job, on a boot image that is its
  # patch level, so nothing is upgraded underneath the job.
  local units=(apt-daily.timer apt-daily-upgrade.timer apt-daily.service
    apt-daily-upgrade.service unattended-upgrades.service)
  systemctl stop "${units[@]}" 2>/dev/null
  systemctl mask "${units[@]}" 2>/dev/null
  # Believe the state, not the two commands: a unit that is still running, or that a timer
  # can still start, is the failure this is here to prevent.
  local unit
  for unit in "${units[@]}"; do
    if systemctl is-active --quiet "$unit"; then
      say "$unit is still running"
      return 1
    fi
    if [ "$(systemctl is-enabled "$unit" 2>/dev/null)" != "masked" ]; then
      say "$unit is not masked"
      return 1
    fi
  done
  say "automatic upgrades are off: every unit stopped and masked"
}

ensure_docker() {
  # The boot image brings the GPU driver and the NVIDIA Container Toolkit (the piece that
  # hands the GPU to a container) but not Docker, so the first boot installs Docker from
  # the distribution and registers the toolkit with it. Later boots find both. An image
  # without the toolkit gets it from NVIDIA's package repository.
  export DEBIAN_FRONTEND=noninteractive
  # An upgrade stopped above, or an installation cut short by a reset, leaves packages
  # unpacked and not configured; finish that before anything is installed or trusted.
  dpkg --configure -a || return 1
  if ! command -v docker >/dev/null; then
    say "installing Docker"
    apt-get update -q && apt-get install -y -q -o DPkg::Lock::Timeout=300 docker.io || return 1
  fi
  if ! command -v nvidia-ctk >/dev/null; then
    say "installing the NVIDIA Container Toolkit"
    local key=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | gpg --dearmor --yes -o "$key" &&
      curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list |
      sed "s#deb https://#deb [signed-by=$key] https://#g" \
        >/etc/apt/sources.list.d/nvidia-container-toolkit.list &&
      apt-get update -q &&
      apt-get install -y -q -o DPkg::Lock::Timeout=300 nvidia-container-toolkit || return 1
  fi
  systemctl enable --now docker || return 1
  if ! docker info --format '{{range $k, $v := .Runtimes}}{{$k}} {{end}}' | grep -qw nvidia; then
    nvidia-ctk runtime configure --runtime=docker && systemctl restart docker || return 1
  fi
  docker info >/dev/null || return 1
  docker --version && nvidia-ctk --version | head -1
}

gpu_in_container() {
  # The check that would have caught the failure of the first run before any work: a
  # new process in a container of the job's image has to find the GPU.
  run_in "$1" -- -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"
}

task_probe() {
  # What the machine is, and whether a container sees the GPU. Changes nothing.
  nproc
  free -g | head -2
  df -h / | tail -1
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  docker --version
  docker info --format '{{range $k, $v := .Runtimes}}{{$k}} {{end}}'
  run_in "$PIPELINE_IMAGE" -- -c "
import torch
print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))
x = torch.randn(2048, 2048, device='cuda', dtype=torch.half)
print('half-precision product on the device:', float((x @ x).float().abs().mean()))
"
}

fetch_inputs() {
  # --no-clobber: a file that is already there from an earlier boot is not fetched again.
  # The archive is checked against its recorded checksum when the job unpacks it.
  gcloud storage cp --no-clobber "gs://$BUCKET/input/bdd100k_images_100k.zip" "$WORK/data/raw/bdd100k/" &&
    gcloud storage cp --no-clobber "gs://$BUCKET/input/bdd100k/*" "$WORK/artifacts/bdd100k/"
}

task_embed() {
  fetch_inputs || return 1
  chown -R "$RUN_AS" "$WORK/data" "$WORK/artifacts" "$WORK/mlruns"
  # shellcheck disable=SC2086  # the roles are several words on purpose
  run_in "$PIPELINE_IMAGE" -- scripts/embed_job.py --roles $ROLES --workers "$WORKERS"
}

task_bench() {
  # Needs the images the embedding job unpacked.
  chown -R "$RUN_AS" "$WORK/artifacts" "$WORK/mlruns"
  local bench=(scripts/bench_throughput.py --config configs/bench_cloud.yaml --out artifacts/bench_cloud)
  run_in "$BENCH_IMAGE" -- "${bench[@]}" all || return 1
  run_in "$BENCH_IMAGE" -- "${bench[@]}" loader
}

say "boot $BOOT, tasks '$TASKS'"
if [ "$POWER_OFF" = "true" ]; then
  # The cut-off behind everything else: whatever hangs below, an installation, a pull, an
  # upload, the machine turns itself off after this long. A later boot sets it again.
  shutdown -h "+$MAX_MINUTES" "the batch machine's time limit" 2>/dev/null
  say "the machine turns itself off in $MAX_MINUTES minutes at the latest"
fi
[ "$METADATA_OK" = true ] || {
  say "the instance metadata could not be read"
  finish 1
}
if [ -z "$TASKS" ]; then
  say "no task given"
  finish 0
fi
hold_upgrades || {
  say "automatic upgrades could not be held"
  finish 1
}

# The driver of the boot image may still be setting itself up right after the first boot.
for _ in $(seq 60); do
  nvidia-smi >/dev/null 2>&1 && break
  sleep 10
done
nvidia-smi >/dev/null 2>&1 || {
  say "no GPU driver after ten minutes"
  finish 1
}

ensure_docker || {
  say "no container runtime"
  finish 1
}
gcloud auth configure-docker "$REGISTRY" --quiet || finish 1
for image in "$PIPELINE_IMAGE" "$BENCH_IMAGE"; do
  [ -z "$image" ] && continue
  docker pull --quiet "$image" || finish 1
  gpu_in_container "$image" || {
    say "a container of $image does not see the GPU"
    finish 1
  }
done

for task in $TASKS; do
  say "task $task"
  case "$task" in
  probe) task_probe ;;
  embed) task_embed ;;
  bench) task_bench ;;
  *) say "unknown task '$task'" && false ;;
  esac || finish 1
  say "task $task done"
done
finish 0
