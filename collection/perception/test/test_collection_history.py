"""Synthetic provenance checks. Does not access participant data or networks."""
import hashlib
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from collection_history import reconstruct


class HistoryTest(unittest.TestCase):
    def fixture(self):
        labels = {"text": "Sentence", "interpretation_1": "One", "interpretation_2": "Two"}
        row = {"pair_id": "p1", "interpretation_id": "r2", "created_at": "2026-08-25T12:00:00Z",
               "candidate_labels": labels,
               "candidate_label_fingerprint": hashlib.sha256(json.dumps(labels, ensure_ascii=False, sort_keys=True).encode()).hexdigest()}
        deployments = [{"id": "deployment", "status": "REMOVED", "createdAt": "2026-08-24T00:00:00Z",
                        "meta": {"commitHash": "a" * 40}}]
        def read_git(commit, path):
            return json.dumps([{"pair_id": "p1", **labels}]).encode() if path.endswith("json") else b"source"
        return [row], deployments, read_git

    def test_identical_deployed_labels(self):
        evidence, labels = reconstruct(*self.fixture())
        self.assertEqual(evidence["method"], "reconstructed_deployment_history")
        self.assertEqual(labels["p1"]["interpretation_2"], "Two")

    def test_bad_metadata_and_missing_history_fail_closed(self):
        for field, value in (("pair_id", "missing"), ("interpretation_id", "2"), ("candidate_label_fingerprint", "x")):
            rows, deployments, read = self.fixture()
            rows[0][field] = value
            with self.assertRaises(ValueError): reconstruct(rows, deployments, read)
        rows, deployments, read = self.fixture()
        deployments[0]["createdAt"] = "2026-08-26T00:00:00Z"
        with self.assertRaises(ValueError): reconstruct(rows, deployments, read)

    def test_changed_versions_are_not_guessed(self):
        rows, deployments, read = self.fixture()
        deployments.append({"id": "other", "status": "REMOVED", "createdAt": "2026-08-25T06:00:00Z",
                            "meta": {"commitHash": "b" * 40}})
        rows.append({**rows[0], "created_at": "2026-08-24T12:00:00Z"})
        def changed(commit, path):
            data = read(commit, path)
            return data.replace(b'"One"', b'"Changed"') if commit == "b" * 40 else data
        with self.assertRaises(ValueError): reconstruct(rows, deployments, changed)

    def test_new_export_requires_candidate_text_and_reading_to_match_history(self):
        rows, deployments, read = self.fixture()
        rows[0].pop("candidate_labels")
        rows[0].pop("candidate_label_fingerprint")
        rows[0].update(text="Sentence", candidate_intended_interpretation="Two")
        evidence, labels = reconstruct(rows, deployments, read)
        self.assertEqual(labels["p1"]["interpretation_1"], "One")
        for field in ("text", "candidate_intended_interpretation"):
            bad = [{**rows[0], field: "Mismatch"}]
            with self.assertRaises(ValueError): reconstruct(bad, deployments, read)


if __name__ == "__main__":
    unittest.main()
