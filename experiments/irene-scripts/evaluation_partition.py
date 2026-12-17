"""Derive evaluation membership without changing inference inputs or evidence.

This module deliberately does not import the inference runner. Apply it to
metadata copies after checking an archived run against its original metadata
and request identities. It changes only ``view``; it never changes reference
labels, prompts, audio locators, or saved model predictions.
"""

from collections import Counter, defaultdict
from collections.abc import Mapping
from copy import deepcopy


PARTITION_CHOICES = ("historical", "perceived")
VIEWS = ("contrast", "perception")
REQUIRED_FIELDS = (
    "recording_id", "speaker_pair_id", "speaker_id", "pair_id", "text",
    "interpretation_1", "interpretation_2", "label", "view",
)
MATERIAL_FIELDS = (
    "speaker_id", "pair_id", "text", "interpretation_1", "interpretation_2",
)
RULE = (
    "A Contrast pair contains exactly two recordings with the same speaker, "
    "item, target text and interpretation options, and different validated "
    "perceived labels. Agreement with requested readings is not required. "
    "All other recordings belong to Perception."
)


def _validated_rows(rows):
    result, seen = [], set()
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"Metadata row {index} must be a mapping")
        missing = [field for field in REQUIRED_FIELDS if field not in row]
        if missing:
            raise ValueError(f"Metadata row {index} is missing fields: {missing}")
        for field in REQUIRED_FIELDS:
            if not isinstance(row[field], str) or not row[field].strip():
                raise ValueError(f"Metadata row {index} has an invalid {field}")
        if row["recording_id"] in seen:
            raise ValueError(f"Duplicate recording_id: {row['recording_id']}")
        seen.add(row["recording_id"])
        if row["label"] not in ("r1", "r2"):
            raise ValueError(f"Metadata row {index} has an invalid label")
        if row["view"] not in VIEWS:
            raise ValueError(f"Metadata row {index} has an invalid view")
        if row["interpretation_1"] == row["interpretation_2"]:
            raise ValueError(f"Metadata row {index} has identical interpretation options")
        result.append(dict(row))
    return result


def _groups(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["speaker_pair_id"]].append(row)
    return groups


def _is_contrast_pair(group):
    return (
        len(group) == 2
        and {row["label"] for row in group} == {"r1", "r2"}
        and len({tuple(row[field] for field in MATERIAL_FIELDS) for row in group}) == 1
    )


def _counts(rows):
    result = {}
    for view in VIEWS:
        selected = [row for row in rows if row["view"] == view]
        groups = _groups(selected)
        result[view] = {
            "recordings": len(selected),
            "speakers": len({row["speaker_id"] for row in selected}),
            "items": len({row["pair_id"] for row in selected}),
            "pair_groups": len(groups),
            "complete_pairs": sum(len(group) == 2 for group in groups.values()),
            "contrasting_pairs": sum(_is_contrast_pair(group) for group in groups.values()),
            "labels": dict(sorted(Counter(row["label"] for row in selected).items())),
        }
        if all("category" in row for row in selected):
            result[view]["categories"] = dict(sorted(Counter(row["category"] for row in selected).items()))
    return result


def repartition_metadata(rows, partition="perceived"):
    """Return fresh metadata rows and a deterministic, JSON-compatible audit.

    ``historical`` retains each source row's membership. ``perceived`` groups
    the entire supplied metadata collection by ``speaker_pair_id`` and applies
    :data:`RULE`. Supply full metadata before selecting a model/task/condition;
    otherwise an absent partner is necessarily treated as an incomplete pair.

    Row order and all non-view fields are preserved, including extra fields.
    Output rows are deep copies, so downstream annotation cannot mutate the
    supplied metadata. No dataset-specific counts are hardcoded here.
    """
    if partition not in PARTITION_CHOICES:
        raise ValueError(f"Unknown partition {partition!r}; choose from {PARTITION_CHOICES}")
    source = _validated_rows(rows)
    groups = _groups(source)
    eligible_groups = {key for key, group in groups.items() if _is_contrast_pair(group)}
    revised = deepcopy(source)
    if partition == "perceived":
        for row in revised:
            row["view"] = "contrast" if row["speaker_pair_id"] in eligible_groups else "perception"

    promoted, demoted, moved_pairs = [], [], set()
    for old, new in zip(source, revised):
        if old["view"] != new["view"]:
            (promoted if new["view"] == "contrast" else demoted).append(new["recording_id"])
            moved_pairs.add(new["speaker_pair_id"])
    ids_unchanged = [row["recording_id"] for row in source] == [row["recording_id"] for row in revised]
    non_view_unchanged = all(
        {key: value for key, value in old.items() if key != "view"}
        == {key: value for key, value in new.items() if key != "view"}
        for old, new in zip(source, revised)
    )
    if not ids_unchanged or not non_view_unchanged:
        raise AssertionError("Partitioning changed recording identity or non-view metadata")
    audit = {
        "schema_version": 1,
        "partition": partition,
        "rule": RULE if partition == "perceived" else "Preserve source evaluation membership unchanged.",
        "recordings": len(source),
        "before": _counts(source),
        "after": _counts(revised),
        "eligible_contrast_pairs_under_perceived_rule": len(eligible_groups),
        "promoted_recording_ids": sorted(promoted),
        "demoted_recording_ids": sorted(demoted),
        "moved_recording_ids": sorted(promoted + demoted),
        "moved_speaker_pair_ids": sorted(moved_pairs),
        "recording_ids_unchanged": ids_unchanged,
        "non_view_fields_unchanged": non_view_unchanged,
    }
    return revised, audit
