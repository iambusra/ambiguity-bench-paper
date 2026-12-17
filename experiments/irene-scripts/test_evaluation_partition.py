"""Offline tests for analysis-only evaluation membership."""

import copy
import json
import unittest

from evaluation_partition import PARTITION_CHOICES, repartition_metadata


def pair(key="pair", labels=("r1", "r2"), view="perception"):
    return [
        dict(recording_id=f"{key}-{index}", speaker_pair_id=key,
             speaker_id="speaker", pair_id="item", text="same words",
             interpretation_1="meaning one", interpretation_2="meaning two",
             label=label, intended_label=("r2" if label == "r1" else "r1"),
             view=view, category="sarcasm", review_flags=[])
        for index, label in enumerate(labels)
    ]


class PartitionTests(unittest.TestCase):
    def test_reversed_requested_readings_are_promoted(self):
        rows = pair()
        revised, audit = repartition_metadata(rows)
        self.assertEqual(PARTITION_CHOICES, ("historical", "perceived"))
        self.assertEqual([row["view"] for row in revised], ["contrast", "contrast"])
        self.assertEqual(audit["after"]["contrast"]["contrasting_pairs"], 1)
        self.assertEqual(audit["promoted_recording_ids"], ["pair-0", "pair-1"])
        self.assertEqual(audit["moved_speaker_pair_ids"], ["pair"])
        self.assertTrue(all(row["label"] != row["intended_label"] for row in revised))

    def test_collapsed_pairs_and_orphans_remain_perception(self):
        rows = pair("collapsed", ("r1", "r1")) + pair("orphan")[:1]
        revised, audit = repartition_metadata(rows)
        self.assertTrue(all(row["view"] == "perception" for row in revised))
        self.assertEqual(audit["after"]["perception"]["recordings"], 3)
        self.assertEqual(audit["after"]["perception"]["complete_pairs"], 1)
        self.assertEqual(audit["after"]["perception"]["pair_groups"], 2)

    def test_source_and_output_do_not_share_nested_mutable_fields(self):
        rows = pair()
        before = copy.deepcopy(rows)
        revised, audit = repartition_metadata(rows)
        self.assertEqual(rows, before)
        self.assertTrue(audit["recording_ids_unchanged"])
        self.assertTrue(audit["non_view_fields_unchanged"])
        for old, new in zip(rows, revised):
            self.assertEqual({k: v for k, v in old.items() if k != "view"},
                             {k: v for k, v in new.items() if k != "view"})
        revised[0]["review_flags"].append("downstream-only")
        self.assertEqual(rows, before)
        json.dumps(audit, allow_nan=False)

    def test_historical_membership_is_preserved(self):
        rows = pair("existing", view="contrast") + pair("reversed")
        revised, audit = repartition_metadata(rows, "historical")
        self.assertEqual(revised, rows)
        self.assertIsNot(revised[0], rows[0])
        self.assertEqual(audit["moved_recording_ids"], [])
        self.assertEqual(audit["after"]["contrast"]["recordings"], 2)
        self.assertEqual(audit["eligible_contrast_pairs_under_perceived_rule"], 2)

    def test_same_material_is_required(self):
        for field in ("speaker_id", "pair_id", "text", "interpretation_1", "interpretation_2"):
            with self.subTest(field=field):
                rows = pair(view="contrast")
                rows[1][field] += " changed"
                revised, audit = repartition_metadata(rows)
                self.assertTrue(all(row["view"] == "perception" for row in revised))
                self.assertEqual(audit["demoted_recording_ids"], ["pair-0", "pair-1"])

    def test_more_than_two_recordings_are_not_a_complete_pair(self):
        rows = pair()
        extra = copy.deepcopy(rows[0])
        extra["recording_id"] = "third"
        revised, _ = repartition_metadata(rows + [extra])
        self.assertTrue(all(row["view"] == "perception" for row in revised))

    def test_invalid_metadata_is_rejected(self):
        bad = []
        rows = pair(); rows.append(copy.deepcopy(rows[0])); bad.append(rows)
        rows = pair(); del rows[0]["text"]; bad.append(rows)
        rows = pair(); rows[0]["speaker_id"] = " "; bad.append(rows)
        rows = pair(); rows[0]["label"] = "unknown"; bad.append(rows)
        rows = pair(); rows[0]["view"] = "train"; bad.append(rows)
        rows = pair(); rows[0]["interpretation_2"] = rows[0]["interpretation_1"]; bad.append(rows)
        bad.append([None])
        for rows in bad:
            with self.subTest(rows=rows):
                with self.assertRaises(ValueError):
                    repartition_metadata(rows)
        with self.assertRaises(ValueError):
            repartition_metadata(pair(), "unsupported")

    def test_empty_input_has_a_serializable_audit(self):
        revised, audit = repartition_metadata([])
        self.assertEqual(revised, [])
        self.assertEqual(audit["after"]["contrast"]["recordings"], 0)
        self.assertEqual(audit["moved_recording_ids"], [])
        json.dumps(audit, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
