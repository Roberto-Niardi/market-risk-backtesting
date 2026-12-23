"""Verify the frozen implementation and the saved public test-result hashes."""

import hashlib
import json
from pathlib import Path

from market_risk.data import sha256
from market_risk.protocol import verify_frozen_protocol


def main():
    root = Path(__file__).resolve().parent
    protocol = verify_frozen_protocol(root)
    audit = json.loads((root / "results/test/final_evaluation_audit.json").read_text(encoding="utf-8"))
    if sha256(root / "results/frozen_protocol.json") != audit["frozen_protocol_sha256"]:
        raise ValueError("Unexpected frozen-protocol fingerprint")
    if audit["source_archive_sha256"] != protocol["source"]["archive_sha256"]:
        raise ValueError("Unexpected source archive fingerprint")
    runner_hash = hashlib.sha256((root / "run_final_backtest.py").read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    if runner_hash != audit["runner_sha256_normalized_lf"]:
        raise ValueError("Final-evaluation orchestration changed")
    if audit["test_dates"] != protocol["returns"]["test_rows"] or audit["test_selection_or_retuning"]:
        raise ValueError("Final evaluation audit violates protocol")
    for name, fingerprint in audit["public_results_sha256"].items():
        if sha256(root / "results/test" / name) != fingerprint:
            raise ValueError(f"Public test result failed integrity check: {name}")
    print(f"Frozen implementation and {len(audit['public_results_sha256'])} public test results verified.")


if __name__ == "__main__":
    main()
