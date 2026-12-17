import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
import wave
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_hf_snapshot import signal_metrics, flags_for, inspect, duplicate_groups


class AudioQualityTests(unittest.TestCase):
    def test_digital_silence_is_flagged_and_json_safe(self):
        result = {**signal_metrics(np.zeros((48000, 1)), 48000), "decode_ok": True, "channels": 1}
        self.assertTrue(result["digital_silence"])
        self.assertIsNone(result["rms_dbfs"])
        self.assertIn("silent_audio", flags_for(result))
        self.assertIn("very_quiet", flags_for(result))
        json.dumps(result, allow_nan=False)

    def test_antiphase_stereo_does_not_cancel(self):
        tone = .1 * np.sin(np.arange(48000) * 2 * np.pi * 440 / 48000)
        result = signal_metrics(np.column_stack((tone, -tone)), 48000)
        self.assertFalse(result["digital_silence"])
        self.assertAlmostEqual(result["rms_dbfs"], -23.0103, places=3)
        self.assertEqual(result["silence_sec"], 0)

    def test_integer_rails_and_compressed_overload_differ(self):
        x = np.array([0, 32766 / 32768, 32767 / 32768, -32767 / 32768, -1])[:, None]
        pcm = signal_metrics(x, 48000, "pcm_s16le", 16)
        self.assertEqual(pcm["full_scale_samples"], 2)
        self.assertEqual(pcm["full_scale_kind"], "integer_pcm_rail")
        compressed = signal_metrics(x, 48000, "mp3", 0)
        self.assertEqual(compressed["full_scale_samples"], 1)
        self.assertEqual(compressed["full_scale_kind"], "decoded_overload")

    def test_silence_runs_and_partial_frame_weighting(self):
        x = np.r_[np.zeros(13000), np.full(48000, .1), np.zeros(17000)][:, None]
        result = signal_metrics(x, 48000)
        self.assertAlmostEqual(result["duration_sec"], 78000 / 48000)
        self.assertAlmostEqual(result["leading_silence_sec"], .26)
        self.assertLessEqual(result["silence_sec"], 30000 / 48000)
        self.assertGreater(result["trailing_silence_sec"], .33)

    def test_nonfinite_signal_rejected(self):
        with self.assertRaises(ValueError):
            signal_metrics(np.array([[np.nan]]), 48000)

    def test_duplicate_groups_exclude_missing_hashes(self):
        rows = [{"hf_path": "a", "hash": "same"}, {"hf_path": "b", "hash": "same"}, {"hf_path": "c"}]
        self.assertEqual(duplicate_groups(rows, "hash"), [["a", "b"]])

    def test_corrupt_file_does_not_abort_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "bad.wav"
            p.write_bytes(b"not audio")
            row = inspect({"local_path": str(p), "hf_path": "bad.wav",
                           "expected_sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "expected_bytes": p.stat().st_size})
            self.assertFalse(row["decode_ok"])
            self.assertIn("probe_error", row["quality_flags"])

    def test_native_stereo_rate_and_checksum_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "stereo.wav"
            tone = (3000 * np.sin(np.arange(44100) * 2 * np.pi * 440 / 44100)).astype('<i2')
            with wave.open(str(p), "wb") as w:
                w.setparams((2, 2, 44100, 0, "NONE", "not compressed"))
                w.writeframes(np.column_stack((tone, -tone)).astype('<i2').tobytes())
            row = inspect({"local_path": str(p), "hf_path": "stereo.wav",
                           "expected_sha256": "0" * 64, "expected_bytes": p.stat().st_size})
            self.assertTrue(row["decode_ok"])
            self.assertEqual(row["channels"], 2)
            self.assertEqual(row["sample_rate_hz"], 44100)
            self.assertFalse(row["digital_silence"])
            self.assertIn("checksum_mismatch", row["quality_flags"])


if __name__ == "__main__":
    unittest.main()
