# SPDX-License-Identifier: Apache-2.0
"""Shared, deterministic Step 6D scene selection. No model or ROS imports."""

from collections import Counter, defaultdict
from hashlib import sha256

from alpasim_dataset_tools import capture_identity as ci

from auto_annotation import maps


def cohort(count=None):
    """Stratify on release and split, retaining the lowest ID in each stratum for QA."""
    choices = maps.selection()
    groups = defaultdict(list)
    for s, row in choices.items():
        groups[row["hf_revision"], row["split"]].append(s)
    if count is None:
        selected = list(choices)
    else:
        if not 20 <= count <= 30 or not len(groups) <= count <= len(choices):
            raise ValueError("Choose 20 to 30 scenes for a pilot.")
        quota = Counter({key: 1 for key in groups})
        for _ in range(count - len(groups)):
            # Largest remaining deficit with deterministic tie breaks.
            key = max(
                (k for k in groups if quota[k] < len(groups[k])),
                key=lambda k: (count * len(groups[k]) - quota[k] * len(choices), k),
            )
            quota[key] += 1
        selected = []
        for key, members in groups.items():
            first = min(members)
            members.sort(key=lambda s: sha256(("6d-v1/" + s).encode()).digest())
            selected.append(first)
            selected.extend([s for s in members if s != first][: quota[key] - 1])
    rows = [choices[s] for s in sorted(selected)]
    return dict(
        format="nurec-6d-selection-v1",
        split_sha256=maps.SPLIT_SHA,
        pilot_size=count,
        scenes=rows,
    )


def read(path):
    plan = ci.read_json(path)
    if plan != cohort(plan["pilot_size"]):
        raise ValueError(f"Unexpected or modified batch selection in {path}")
    return plan


def restrict(candidates, path):
    """Filter after the recorder has pinned each release. Never replace a missing scene."""
    plan = read(path)
    expected = {r["scene_id"]: r["preferred_artifact_uuid"] for r in plan["scenes"]}
    selected = [(s, e) for s, e in candidates if s in expected]
    if (
        len(selected) != len(expected)
        or {s for s, _ in selected} != set(expected)
        or any(
            len(e["candidates"]) != 1 or e["candidates"][0]["uuid"] != expected[s]
            for s, e in selected
        )
    ):
        missing = sorted(set(expected) - {s for s, _ in selected})
        raise ValueError(
            f"Missing or inconsistent frozen candidates, first missing IDs {missing[:3]}"
        )
    print(f"Step 6D scope: {len(selected)} pinned scenes, plan {path}", flush=True)
    return selected
