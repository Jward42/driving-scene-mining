"""Cross-role content checks, fit-only filtering and one-shot LoRA evaluation."""

import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import numpy as np
import pytest

from dsm.data import folds, splits, training
from dsm.finetune import records
from dsm.triage import evaluate
from tests.test_tuning import load_script


def test_exact_duplicate_is_withheld_from_training_only(tmp_path, monkeypatch):
    roles = {"probe_train": ["one", "two"], "dev": ["three"], "test": ["four"]}
    for role, ids in roles.items():
        root = tmp_path / splits.ROLE_TO_OFFICIAL[role]
        root.mkdir()
        for name in ids:
            (root / f"{name}.jpg").write_bytes(name.encode())
    monkeypatch.setattr(training, "EXCLUDED", {})
    training.verify_images(tmp_path, roles)
    (tmp_path / "test/four.jpg").write_bytes(b"two")
    with pytest.raises(splits.SplitMismatchError):
        training.verify_images(tmp_path, roles)
    h = hashlib.sha256(b"two").hexdigest()
    monkeypatch.setattr(training, "EXCLUDED", {h: h})
    training.verify_images(tmp_path, roles)
    made = folds.assign(roles["probe_train"], seed=0, parts=10)
    assert made["fit"] + made["val"] == ["one"]
    assert roles["test"] == ["four"]
    (tmp_path / "val/three.jpg").write_bytes(b"one")
    with pytest.raises(splits.SplitMismatchError):
        training.verify_images(tmp_path, roles)


def test_training_exclusion_is_applied_before_probe_sampling(monkeypatch):
    import pyarrow as pa

    script = load_script("linear_probe")
    ids = ["first", "second", "third"]
    table = pa.table({"image_id": ids, **{t: ids for t in script.LABEL_TYPES}})
    monkeypatch.setattr(script.store, "load", lambda *a, **kw: (ids, np.arange(3)))
    monkeypatch.setattr(splits, "load_labels", lambda *a: table)
    monkeypatch.setattr(training, "eligible", lambda i: i != "second")
    spec = script.ModelSpec(name="m", pretrained="p", resize_mode="longest")
    x, labels = script.labeled("probe_train", Path("pool"), spec)
    assert x.tolist() == [0, 2]
    assert labels["weather"] == ["first", "third"]
    assert script.labeled("dev", Path("dev"), spec)[0].tolist() == [0, 1, 2]


def test_exclusion_affects_threshold_selection_but_preserves_role_counts():
    labels = evaluate.Labels(np.array([0.9, 0.6]), np.zeros(2, int), np.ones(2, bool))
    result = evaluate.run(
        labels, ("a",), evaluate.Settings((0.9,)), fit_mask=np.array([True, False])
    )
    rule = result.results[(0.9, "per_class")]
    assert rule.policy.thresholds == (0.9,)
    assert (rule.fit.n, rule.fit.accepted) == (2, 1)


def test_adapter_verified_bytes_and_identity(tmp_path):
    path = tmp_path / "adapter.safetensors"
    path.write_bytes(b"one")
    expected = {"fit_sha256": "fit", "arm": "real", "seed": 0}
    meta = {**expected, "adapter_sha256": hashlib.sha256(b"one").hexdigest()}
    (tmp_path / "training.json").write_text(json.dumps(meta))
    _, verified = records.load_adapter(tmp_path, expected)
    path.write_bytes(b"two")
    assert verified == b"one"
    with pytest.raises(ValueError, match="checksum"):
        records.load_adapter(tmp_path, expected)
    with pytest.raises(ValueError, match="fit_sha256"):
        records.load_adapter(tmp_path, {"fit_sha256": "old"})


def test_dev_gate_requires_the_same_model_and_inputs(tmp_path):
    dev = tmp_path / "dev.json"
    adapters, inputs = {"real": "a"}, {"config_sha256": "cfg"}
    with pytest.raises(ValueError, match="dev first"):
        records.require_dev(dev, adapters, inputs)
    good = {"role": "dev", "ruler": {"passed": True}, "adapters": adapters, "inputs": inputs}
    records.publish(dev, json.dumps(good))
    records.require_dev(dev, adapters, inputs)
    for bad in ({"role": "test"}, {"ruler": {"passed": False}}, {"adapters": {}}, {"inputs": {}}):
        records.publish(dev, json.dumps(good | bad))
        with pytest.raises(ValueError, match="passed dev"):
            records.require_dev(dev, adapters, inputs)


def test_only_one_claim_survives_concurrent_preflights_and_a_crash(tmp_path, monkeypatch):
    report = tmp_path / "lora_test.json"
    monkeypatch.setattr(splits, "DEFAULT_ACCESS_LOG", tmp_path / "access")
    barrier = Barrier(2)
    original = records.check_available

    def synchronized(path):
        marker = original(path)
        barrier.wait(timeout=10)
        return marker

    def attempt(n):
        try:
            records.claim_test(report, {"run": n})
            return True
        except FileExistsError:
            return False

    monkeypatch.setattr(records, "check_available", synchronized)
    with ThreadPoolExecutor(max_workers=2) as executor:
        assert sum(executor.map(attempt, range(2))) == 1
    assert not report.exists()
    with pytest.raises(ValueError, match="already attempted"):
        records.claim_test(report, {})


def test_results_and_existing_access_log_each_prevent_retry(tmp_path, monkeypatch):
    report = tmp_path / "lora_test.json"
    log = tmp_path / "access"
    monkeypatch.setattr(splits, "DEFAULT_ACCESS_LOG", log)
    for path in (report, report.with_suffix(".md")):
        path.touch()
        with pytest.raises(ValueError, match="already attempted"):
            records.check_available(report)
        path.unlink()
    log.write_text(json.dumps({"purpose": records.PURPOSE}))
    with pytest.raises(ValueError, match="already recorded"):
        records.check_available(report)


def test_lora_cli_refuses_locked_or_used_test_before_loading_data(tmp_path, monkeypatch):
    script = load_script("eval_lora")
    config = Path(script.__file__).resolve().parents[1] / "configs/lora.l1.yaml"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(splits, "load_labels", lambda *a, **kw: pytest.fail("read labels"))
    args = ["eval_lora.py", "--config", str(config), "--role", "test"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit, match="requires --unlock-test"):
        script.main()
    args.append("--unlock-test")
    _, report = script.report_paths("test")
    report.parent.mkdir()
    records.claim_test(report, {"interrupted": True})
    with pytest.raises(ValueError, match="already attempted"):
        script.main()
