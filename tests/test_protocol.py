import tempfile
import unittest
from pathlib import Path

from market_risk.protocol import FROZEN_FILES, PROTOCOL, freeze_protocol, verify_frozen_protocol


class TestProtocol(unittest.TestCase):
    def test_freeze_validation_and_drift(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in FROZEN_FILES:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"# original\r\n")
            path = freeze_protocol(root, "2026-12-22")
            self.assertTrue(path.is_file())
            self.assertEqual(verify_frozen_protocol(root), PROTOCOL)
            source = root / FROZEN_FILES[0]
            source.write_bytes(b"# original\n")
            self.assertEqual(verify_frozen_protocol(root), PROTOCOL)
            source.write_text("# changed\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_frozen_protocol(root)
            with self.assertRaises(FileExistsError):
                freeze_protocol(root, "2026-12-22")


if __name__ == "__main__":
    unittest.main()
