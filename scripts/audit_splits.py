"""Check the pinned fit exclusions against all JPEGs without opening any label file."""

import json
from pathlib import Path

from dsm.data import splits, training


def main() -> None:
    roles = {role: splits.load_ids(role) for role in splits.ROLES}
    training.verify_images(Path("data/raw/bdd100k/images/100k"), roles)
    eligible = [i for i in roles["probe_train"] if training.eligible(i)]
    summary = {
        "excluded": len(training.EXCLUDED),
        "eligible": len(eligible),
        "eligible_ids_sha256": splits.checksum(eligible),
    }
    Path("artifacts/training_pool.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
