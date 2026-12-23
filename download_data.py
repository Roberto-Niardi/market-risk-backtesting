"""Acquire the exact official source archive used in the frozen protocol."""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

from market_risk.data import SOURCE_SHA256, SOURCE_URL, sha256


def acquire_reference_archive(destination: Path, local: Path | None = None) -> Path:
    destination = Path(destination)
    if destination.exists():
        if sha256(destination) != SOURCE_SHA256:
            raise ValueError(f"Existing archive has an unexpected SHA-256; it was not overwritten: {destination}")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix="download_", suffix=".zip", delete=False) as handle:
        candidate = Path(handle.name)
        try:
            if local is not None:
                with Path(local).open("rb") as source:
                    shutil.copyfileobj(source, handle)
            else:
                with urlopen(SOURCE_URL, timeout=60) as response:
                    shutil.copyfileobj(response, handle)
        except Exception:
            handle.close()
            candidate.unlink(missing_ok=True)
            raise
    fingerprint = sha256(candidate)
    if fingerprint != SOURCE_SHA256:
        candidate_name = destination.parent / f"unmatched_{fingerprint[:16]}.zip"
        if candidate_name.exists():
            candidate.unlink()
        else:
            candidate.rename(candidate_name)
        raise ValueError(f"Archive differs from the reference vintage (SHA-256 {fingerprint}). "
                         f"It was retained separately at {candidate_name}; no frozen evaluation was rerun. "
                         "Obtain the original archive that matches the reference hash.")
    candidate.rename(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-local", type=Path, help="Use an existing official archive rather than downloading a newer vintage")
    parser.add_argument("--destination", type=Path, default=Path("data/raw/10_Industry_Portfolios_daily_CSV.zip"))
    args = parser.parse_args()
    path = acquire_reference_archive(args.destination, args.from_local)
    print(f"Verified reference archive: {path}\nSHA-256: {SOURCE_SHA256}")


if __name__ == "__main__":
    main()
