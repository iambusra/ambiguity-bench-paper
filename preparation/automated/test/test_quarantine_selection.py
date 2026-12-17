import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from quarantine_unusable_20260909 import select_rows

SPEAKER = "synthetic_approved_session"


class SelectionTests(unittest.TestCase):
    def rows(self):
        return [{"hf_path": f"audio/{i}.wav", "speaker_id": SPEAKER if i < 22 else "other",
                 "digital_silence": i >= 22, "source": "railway_snapshot",
                 "decode_ok": True, "checksum_ok": True} for i in range(25)]

    def test_only_exact_approved_set(self):
        rows = self.rows() + [{"hf_path": "quiet.wav", "speaker_id": "review_only", "quality_flags": ["very_quiet", "mostly_silence"]}]
        self.assertEqual(len(select_rows(rows, SPEAKER)), 25)

    def test_changed_count_is_blocked(self):
        with self.assertRaises(ValueError):
            select_rows(self.rows()[:-1], SPEAKER)

    def test_changed_source_or_integrity_is_blocked(self):
        for key,value in (("source","previous_native"),("checksum_ok",False),("decode_ok",False)):
            rows = copy.deepcopy(self.rows())
            rows[0][key] = value
            with self.assertRaises(ValueError):
                select_rows(rows, SPEAKER)

    def test_overlapping_categories_are_blocked(self):
        rows = self.rows()
        rows[0]["digital_silence"] = True
        rows[-1]["digital_silence"] = False
        with self.assertRaises(ValueError):
            select_rows(rows, SPEAKER)


if __name__ == "__main__":
    unittest.main()
