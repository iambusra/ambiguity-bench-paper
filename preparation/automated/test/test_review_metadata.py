import csv
import hashlib
import io
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from export_review_metadata import annotations, annotate_csv, annotate_railway, PREFIX


class ReviewMetadataTests(unittest.TestCase):
    def test_boolean_and_unknown_roundtrip_primary_metadata(self):
        labels = {f"data/native/{name}.wav": {"audio_review_decision": "keep", "noisy_but_understandable": val}
            for name, val in (("yes", True), ("no", False), ("old", None))}
        data = b"file_name,text\nyes.wav,one\nno.wav,two\nold.wav,three\nunreviewed.wav,four\n"
        result = list(csv.DictReader(io.StringIO(annotate_csv(data, "native", labels).decode())))
        self.assertEqual([r["noisy_but_understandable"] for r in result], ["true", "false", "", ""])
        self.assertEqual([r["text"] for r in result], ["one", "two", "three", "four"])
        labels = {PREFIX + "/audio/yes.wav": {"sha256": "hash", "audio_review_decision": "keep", "noisy_but_understandable": True}}
        original = [{"destination": "audio/yes.wav", "sha256": "hash", "existing": 42}, {"destination": "audio/new.wav"}]
        updated = annotate_railway(original, labels)
        self.assertIs(updated[0]["noisy_but_understandable"], True)
        self.assertEqual(updated[0]["existing"], 42)
        self.assertIsNone(updated[1]["noisy_but_understandable"])
        self.assertNotIn("noisy_but_understandable", original[0])

    def test_annotations_match_audited_hashes_and_do_not_export_private_notes(self):
        path = "data/native/one.wav"; key = hashlib.sha256(path.encode()).hexdigest()[:24]
        row = {"id": key, "hf_path": path, "sha256": "hash", "decision": "exclude", "notes": "private free text", "reviewed_at": "date"}
        review = {"hf_revision": "rev", "decisions": {key: row}}
        report = {"hf_revision": "rev", "rows": [{"hf_path": path, "file_sha256": "hash"}]}
        result = annotations(review, report)
        self.assertNotIn("notes", result[path])
        self.assertIsNone(result[path]["noisy_but_understandable"])
        self.assertEqual(result[path]["audio_review_decision"], "exclude")
        row["sha256"] = "changed"
        with self.assertRaises(ValueError): annotations(review, report)


if __name__ == "__main__": unittest.main()
