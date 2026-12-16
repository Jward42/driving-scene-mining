# Everything one cloud run of the embedding job needs, and nothing that outlives it:
# a private bucket for inputs and results, a private image repository, a service account
# that can reach exactly those two, a network without any way in, and one GPU machine
# that works through its tasks after booting and then turns itself off.
#
#   terraform apply -var project=<id>                      # bucket, repository, network
#   terraform apply -var project=<id> -var run_machine=true -var tasks="embed" ...
#   terraform destroy -var project=<id>                    # all of it, bucket contents too

locals {
  repository = "${var.region}-docker.pkg.dev/${var.project}/${google_artifact_registry_repository.images.repository_id}"
}

resource "google_project_service" "artifact_registry" {
  service            = "artifactregistry.googleapis.com"
  disable_on_destroy = false
}

# --- storage --------------------------------------------------------------------------------

resource "google_storage_bucket" "work" {
  name     = "${var.name}-${var.project}"
  location = var.region

  # Private, and not by convention: access is decided by IAM on the bucket alone, and the
  # bucket refuses any grant to the public.
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"

  # The stack is temporary, so destroying it removes the objects too. The rule below is
  # the net under a destroy that never happens.
  force_destroy = true

  # A bucket keeps what is deleted from it for seven days unless told otherwise, and
  # bills for it. Nothing here needs to be brought back, so deleted means gone.
  soft_delete_policy {
    retention_duration_seconds = 0
  }
  lifecycle_rule {
    condition {
      age = 14
    }
    action {
      type = "Delete"
    }
  }
}

resource "google_artifact_registry_repository" "images" {
  repository_id = var.name
  location      = var.region
  format        = "DOCKER"
  description   = "Images of the embedding job and of the throughput measurement"
  depends_on    = [google_project_service.artifact_registry]
}

# --- identity of the machine ----------------------------------------------------------------

resource "google_service_account" "machine" {
  account_id   = var.name
  display_name = "Batch machine of the embedding job"
}

# The machine reads everything in the bucket and writes only below output/: it cannot
# replace or delete the inputs it was given.
resource "google_storage_bucket_iam_member" "machine_reads" {
  bucket = google_storage_bucket.work.name
  role   = "roles/storage.objectViewer"
  member = "serviceAccount:${google_service_account.machine.email}"
}

resource "google_storage_bucket_iam_member" "machine_objects" {
  bucket = google_storage_bucket.work.name
  role   = "roles/storage.objectAdmin"
  member = "serviceAccount:${google_service_account.machine.email}"
  condition {
    title      = "results only"
    expression = "resource.name.startsWith(\"projects/_/buckets/${google_storage_bucket.work.name}/objects/output/\")"
  }
}

resource "google_artifact_registry_repository_iam_member" "machine_pull" {
  repository = google_artifact_registry_repository.images.name
  location   = google_artifact_registry_repository.images.location
  role       = "roles/artifactregistry.reader"
  member     = "serviceAccount:${google_service_account.machine.email}"
}

# The guest agent of the boot image sends the start-up script's output to Cloud Logging as
# well as to the serial console; without this role every line is refused.
resource "google_project_iam_member" "machine_logs" {
  project = var.project
  role    = "roles/logging.logWriter"
  member  = "serviceAccount:${google_service_account.machine.email}"
}

# --- network: a way out, no way in ----------------------------------------------------------

locals {
  # The subnet has to be in the region of the machine's zone. That is normally the region
  # of the bucket, but when no zone of that region has an L4 to give, the machine can go
  # where one is, and reads its inputs across regions.
  machine_region = regex("^(.+)-[a-z]$", var.zone)[0]
}

resource "google_compute_network" "net" {
  name                    = var.name
  auto_create_subnetworks = false
}

resource "google_compute_subnetwork" "subnet" {
  name                     = var.name
  network                  = google_compute_network.net.id
  region                   = local.machine_region
  ip_cidr_range            = "10.10.0.0/24"
  private_ip_google_access = true
}

# A new network has no ingress rule, and none is added: the machine is not logged in to.
# It is watched through its serial console and through the logs it copies to the bucket.

# --- the machine ----------------------------------------------------------------------------

resource "google_compute_instance" "machine" {
  count        = var.run_machine ? 1 : 0
  name         = var.name
  machine_type = var.machine_type
  zone         = var.zone

  boot_disk {
    auto_delete = true
    initialize_params {
      image = var.boot_image
      size  = var.disk_gb
      type  = "pd-ssd"
    }
  }

  guest_accelerator {
    type  = "nvidia-l4"
    count = 1
  }

  scheduling {
    # A machine with a GPU cannot be moved to another host while it runs. On spot capacity
    # the provider may take it at any time; it is then stopped, not deleted, so the disk
    # with the finished shards is still there when it is started again.
    on_host_maintenance         = "TERMINATE"
    provisioning_model          = var.spot ? "SPOT" : "STANDARD"
    preemptible                 = var.spot
    automatic_restart           = var.spot ? false : true
    instance_termination_action = var.spot ? "STOP" : null
  }

  network_interface {
    subnetwork = google_compute_subnetwork.subnet.id
    # An ephemeral public address, for outgoing connections only: the first boot installs
    # the container runtime from the distribution's package servers. The network has no
    # rule that lets anything in. A stack that must not have a public address at all needs
    # a NAT gateway instead, or a boot image with the runtime already in it.
    access_config {}
  }

  service_account {
    email  = google_service_account.machine.email
    scopes = ["cloud-platform"]
  }

  metadata = {
    startup-script        = file("${path.module}/startup.sh")
    install-nvidia-driver = "True"
    enable-oslogin        = "TRUE"
    dsm-bucket            = google_storage_bucket.work.name
    dsm-registry          = "${var.region}-docker.pkg.dev"
    dsm-tasks             = var.tasks
    dsm-pipeline-image    = var.pipeline_image
    dsm-bench-image       = var.bench_image
    dsm-roles             = var.roles
    dsm-workers           = tostring(var.workers)
    dsm-power-off         = tostring(var.power_off_when_done)
    dsm-max-minutes       = tostring(var.max_minutes)
  }

  # The tasks and images of a machine are read at boot: changing them means a new boot,
  # which a stop and a start give, so a change of metadata must not replace the machine
  # and with it the disk.
  allow_stopping_for_update = true

  depends_on = [
    google_storage_bucket_iam_member.machine_reads,
    google_storage_bucket_iam_member.machine_objects,
    google_artifact_registry_repository_iam_member.machine_pull,
  ]
}
