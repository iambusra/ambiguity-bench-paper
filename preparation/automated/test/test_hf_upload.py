import copy
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from upload_hf_batch import digest_pair, matches_remote, validate_metadata


class UploadTests(unittest.TestCase):
    def setUp(self):
        self.recording = {"filename": "p_r1_spk_a.wav", "destination": "audio/p_r1_spk_a.wav"}
        self.session = {"speaker_id": "spk_a", "demographics": {"first_language": "Turkish"}}

    def test_allowed_metadata_and_unknown_diagnostic_status(self):
        validate_metadata([self.recording], [{**self.session, "is_diagnostic": None}])

    def test_private_fields_blocked(self):
        for value in ({**self.session, "recruitment_worker_id": "do-not-upload"},
                      {**self.session, "demographics": {"email": "do-not-upload"}},
                      {**self.session, "demographics": {"accent": "contact@example.com"}}):
            with self.assertRaises(ValueError):
                validate_metadata([self.recording], [value])

    def test_unsafe_filename_blocked(self):
        with self.assertRaises(ValueError):
            validate_metadata([{**self.recording, "filename": "../private.wav"}], [self.session])

    def test_remote_hash_and_size_checks(self):
        digest = digest_pair(b"original")
        blob = SimpleNamespace(size=8, lfs=None, blob_id=digest["git_blob"])
        lfs = SimpleNamespace(size=8, lfs=SimpleNamespace(sha256=digest["sha256"]))
        self.assertTrue(matches_remote(blob, digest))
        self.assertTrue(matches_remote(lfs, digest))
        for remote in (blob, lfs):
            damaged = copy.copy(remote)
            damaged.size = 9
            self.assertFalse(matches_remote(damaged, digest))
        lfs.lfs.sha256 = "0" * 64
        self.assertFalse(matches_remote(lfs, digest))


if __name__ == "__main__":
    unittest.main()
