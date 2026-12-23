import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from download_data import acquire_reference_archive


class TestSourceAcquisition(unittest.TestCase):
    def test_import_verified_local_archive_and_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            local = root / "original.zip"
            local.write_bytes(b"reference archive")
            expected = hashlib.sha256(local.read_bytes()).hexdigest()
            target = root / "data" / "reference.zip"
            with patch("download_data.SOURCE_SHA256", expected):
                self.assertEqual(acquire_reference_archive(target, local), target)
                self.assertEqual(target.read_bytes(), local.read_bytes())
                self.assertEqual(acquire_reference_archive(target), target)

    def test_mismatch_does_not_replace_existing_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "reference.zip"
            target.write_bytes(b"different archive")
            with self.assertRaises(ValueError):
                acquire_reference_archive(target)
            self.assertEqual(target.read_bytes(), b"different archive")

    def test_unmatched_candidate_kept_separately(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            local = root / "different.zip"
            local.write_bytes(b"different vintage")
            target = root / "raw" / "reference.zip"
            with self.assertRaises(ValueError):
                acquire_reference_archive(target, local)
            self.assertFalse(target.exists())
            self.assertEqual(len(list(target.parent.glob("unmatched_*.zip"))), 1)


if __name__ == "__main__":
    unittest.main()
