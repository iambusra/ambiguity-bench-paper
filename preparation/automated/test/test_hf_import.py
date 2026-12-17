import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pg_dump_reader import copy_rows, unescape_copy
from prepare_hf_import import fingerprint, inventory_hf, prepare, safe_session, within


class CopyReaderTests(unittest.TestCase):
    def test_unicode_and_escapes(self):
        self.assertEqual(unescape_copy(r"Türkçe\tline\n\\"), "Türkçe\tline\n\\")
        self.assertEqual(unescape_copy(r"\303\274"), "ü")
        self.assertEqual(unescape_copy(r"\xC3\xBC"), "ü")
        self.assertIsNone(unescape_copy(r"\N"))
        self.assertEqual(unescape_copy(r"\\N"), r"\N")

    def test_admin_discarded_without_json_or_escape_decoding(self):
        lines = ["COPY public.ambiguity_study_documents (speaker_id, kind, payload) FROM stdin;\n",
                 "s\tadmin\tmalformed-private-payload\\\n",
                 's\tsession\t{"speaker_id":"s"}\n', "\\.\n"]
        rows = list(copy_rows(lines))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][1]["kind"], "session")

    def test_truncated_table_and_bad_columns(self):
        for lines in (["COPY public.ambiguity_recordings (id) FROM stdin;\n"],
                      ["COPY public.ambiguity_recordings (id) FROM stdin;\n", "a\tb\n"]):
            with self.assertRaises(ValueError):
                list(copy_rows(lines))


class InventoryTests(unittest.TestCase):
    def test_session_allowlist(self):
        payload = {"speaker_id": "s", "recruitment_worker_id": "PRIVATE",
                   "upload_token": "PRIVATE", "demographics": {"first_language": "Turkish", "email": "PRIVATE"},
                   "attention_check": {"passed": True, "secret": "PRIVATE"}}
        result = safe_session({"speaker_id": "s", "payload": json.dumps(payload)})
        self.assertNotIn("PRIVATE", json.dumps(result))
        self.assertIsNone(result["is_diagnostic"])

    def test_label_conflict_is_not_hidden_by_pair_id(self):
        a = {"pair_id": "p", "text": "old", "interpretation_1": "a", "interpretation_2": "b"}
        self.assertNotEqual(fingerprint(a), fingerprint({**a, "text": "new"}))

    def test_path_escape(self):
        with self.assertRaises(ValueError):
            within(Path("/tmp/example"), "../private")

    def test_inventory_keeps_incomplete_and_unknown_diagnostic_sessions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ("native", "non_native"):
                folder = root / "data" / split
                folder.mkdir(parents=True)
                (folder / "metadata.csv").write_text("clip_id,pair_id,actor_id,reading,file_name\n")
            stimuli = root / "stimuli.json"
            stimuli.write_text(json.dumps([{"pair_id": "p", "text": "hello"}]))
            dump = root / "dump"
            dump.write_bytes(b"synthetic fixture")
            session = {"speaker_id": "s", "expected_recordings": 2, "item_pairs": 1,
                       "uploaded_recordings": [{"filename": "p_r1_s.wav"}]}
            recording = {"speaker_id": "s", "pair_id": "p", "interpretation_id": "r1",
                         "filename": "p_r1_s.wav", "sha256": "a" * 64,
                         "byte_size": "44", "object_key": "recordings/p_r1_s.wav"}
            rows = [("ambiguity_recordings", recording),
                    ("ambiguity_study_documents", {"speaker_id": "s", "payload": json.dumps(session)})]
            with patch("prepare_hf_import.dump_rows", return_value=rows), \
                 patch("prepare_hf_import.subprocess.check_output", return_value="fixture-revision\n"):
                report, recordings, sessions = prepare(dump, root, stimuli, "unused")
            self.assertEqual(report["summary"]["sessions_with_consistency_issues"], 1)
            self.assertEqual(report["summary"]["unknown_diagnostic_status_sessions"], 1)
            self.assertIn("incomplete_or_duplicate_reading_pair", recordings[0]["issues"])
            self.assertEqual(recordings[0]["label_status"], "candidate_requires_version_confirmation")

    def test_lfs_pointer_is_not_hashed_as_audio(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ("native", "non_native"):
                folder = root / "data" / split
                folder.mkdir(parents=True)
                with (folder / "metadata.csv").open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=["clip_id", "pair_id", "actor_id", "reading", "file_name"])
                    writer.writeheader()
                    if split == "native":
                        writer.writerow(dict(clip_id="p_r1_s", pair_id="p", actor_id="s", reading="r1", file_name="x.wav"))
                        (folder / "x.wav").write_text("version https://git-lfs.github.com/spec/v1\n")
            records, issues = inventory_hf(root)
            self.assertIsNone(records[0]["sha256"])
            self.assertEqual(issues[0]["issue"], "lfs_pointer_only")


if __name__ == "__main__":
    unittest.main()
