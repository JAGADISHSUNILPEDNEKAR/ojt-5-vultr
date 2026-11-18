"""Rebuild docs/slot_plausibility_reference.json from local BraTS studies.

The slot-plausibility check asserts no fitted threshold — a relation either
holds or it inverts — so this script does not calibrate anything. What it
measures is the check's *behaviour*: whether a correct slot assignment is ever
flagged, and which wrong assignments are caught. Every study is evaluated in
its correct assignment and in all 23 wrong permutations of its four slots.

It calls `app.validation.input_domain.slot_relation_margins` — the same code
the running application calls — so the recorded evidence cannot drift from the
runtime statistic.

It needs the studies on local disk and is therefore a maintenance script, not
part of the served application or its test suite.

Usage (from backend/):
    python scripts/build_slot_plausibility_reference.py --studies ~/Downloads

Reference domain  : BraTS 2021 directories (BraTS2021_*/BraTS2021_*_<mod>.nii.gz)
Also measured     : BraTS-SSA and BraTS-GLI flat files (BraTS-*-<suffix>.nii)
"""

from __future__ import annotations

import argparse
import datetime
import itertools
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.validation.input_domain import (  # noqa: E402
    DOMAIN_MODALITIES,
    SLOT_RELATIONS,
    slot_relation_margins,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _case_access import guard_cases  # noqa: E402

# BraTS 2023+ naming, mapped onto this project's slots.
FLAT_SUFFIX = {"t1": "t1n", "t1ce": "t1c", "t2": "t2w", "flair": "t2f"}

OUTPUT = Path(__file__).resolve().parents[2] / "docs" / "slot_plausibility_reference.json"


def studies(root: Path):
    """Every local study holding all four modalities, with its domain."""
    for directory in sorted(root.glob("BraTS2021_*")):
        # A Finder-duplicated directory ("… 2") is the same study twice.
        if not directory.is_dir() or directory.name.endswith(" 2"):
            continue
        paths = {m: directory / f"{directory.name}_{m}.nii.gz" for m in DOMAIN_MODALITIES}
        if all(p.is_file() for p in paths.values()):
            yield directory.name, "BraTS 2021", paths

    for prefix, domain in (
        ("BraTS-SSA-", "BraTS-SSA"),
        ("BraTS-GLI-", "BraTS 2024 post-treatment"),
    ):
        case_ids = sorted({p.name.rsplit("-", 1)[0] for p in root.glob(f"{prefix}*.nii")})
        for case_id in case_ids:
            paths = {m: root / f"{case_id}-{FLAT_SUFFIX[m]}.nii" for m in DOMAIN_MODALITIES}
            if all(p.is_file() for p in paths.values()):
                yield case_id, domain, paths


def load(paths: dict[str, Path]) -> dict[str, np.ndarray]:
    return {
        modality: np.asanyarray(nib.load(str(path)).dataobj).astype(np.float32)
        for modality, path in paths.items()
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--studies", required=True, help="directory holding the studies")
    parser.add_argument("--out", default=str(OUTPUT))
    args = parser.parse_args()

    root = Path(args.studies).expanduser()
    per_study: dict[str, dict] = {}
    # caught[(a, b)] counts the studies whose a<->b swap was flagged.
    caught: dict[tuple[str, str], int] = {
        pair: 0 for pair in itertools.combinations(DOMAIN_MODALITIES, 2)
    }
    swap_total = 0
    correct_flagged: list[str] = []
    permutation_rows = 0
    permutations_caught = 0

    entries = list(studies(root))
    # Item 20G (F-2): BraTS 2021 cases pass the locked-hold-out guard before any
    # image is read. BraTS-SSA / BraTS-GLI flat files are not BraTS 2021 cases;
    # see docs/dicom_item20g_engineering_audit.md.
    brats2021 = [name for name, domain, _paths in entries if domain == "BraTS 2021"]
    if brats2021:
        guard_cases(brats2021, purpose="slot-plausibility behaviour reference (data inspection only; no prediction)",
                    script="build_slot_plausibility_reference")
    for name, domain, paths in entries:
        volumes = load(paths)
        truth = slot_relation_margins(volumes)
        if truth is None:
            print(f"skip {name}: volumes could not be compared")
            continue

        if any(margin <= 0.0 for margin in truth.values()):
            correct_flagged.append(name)

        swaps: dict[str, dict] = {}
        for permutation in itertools.permutations(DOMAIN_MODALITIES):
            if list(permutation) == list(DOMAIN_MODALITIES):
                continue
            # `permutation[i]` is the TRUE modality placed in slot i.
            assigned = {
                slot: volumes[true_modality]
                for slot, true_modality in zip(DOMAIN_MODALITIES, permutation)
            }
            margins = slot_relation_margins(assigned)
            failed = [k for k, v in (margins or {}).items() if not v > 0.0]
            permutation_rows += 1
            if failed:
                permutations_caught += 1

            moved = [
                i for i, (got, slot) in enumerate(zip(permutation, DOMAIN_MODALITIES))
                if got != slot
            ]
            if len(moved) == 2:
                # Keyed in DOMAIN_MODALITIES order, not alphabetically, so the
                # pair matches the keys `caught` was initialised with.
                pair = (DOMAIN_MODALITIES[moved[0]], DOMAIN_MODALITIES[moved[1]])
                swap_total += 1
                if failed:
                    caught[pair] += 1
                swaps["/".join(pair)] = {
                    "failed_relations": failed,
                    "margins": {k: round(v, 6) for k, v in (margins or {}).items()},
                }

        per_study[name] = {
            "domain": domain,
            "shape": list(volumes[DOMAIN_MODALITIES[0]].shape),
            "correct_margins": {k: round(v, 6) for k, v in truth.items()},
            "correct_flagged": name in correct_flagged,
            "single_pair_swaps": swaps,
        }
        print(f"done {name} ({domain})")
        del volumes

    record = {
        "statistic": (
            "Five ordering relations between the four co-registered volumes, each "
            "percentile-normalised to [0, 1] on their shared foreground. A relation "
            "either holds or inverts; nothing is fitted and there is no threshold."
        ),
        "relations": [dict(entry) for entry in SLOT_RELATIONS],
        "built_on": datetime.date.today().isoformat(),
        "built_by": "backend/scripts/build_slot_plausibility_reference.py",
        "protocol": (
            "Every study is evaluated in its correct slot assignment and in all 23 "
            "wrong permutations of its four slots. A permutation is 'caught' when at "
            "least one relation inverts."
        ),
        "n_studies": len(per_study),
        "observed": {
            "correct_assignments": len(per_study),
            "correct_assignments_flagged": len(correct_flagged),
            "flagged_studies": correct_flagged,
            "permutations_evaluated": permutation_rows,
            "permutations_caught": permutations_caught,
            "single_pair_swaps_evaluated": swap_total,
            "single_pair_swaps_caught": sum(caught.values()),
            "per_swap": [
                {"swap": list(pair), "caught": count, "of": len(per_study)}
                for pair, count in sorted(
                    caught.items(), key=lambda kv: (-kv[1], kv[0])
                )
            ],
        },
        "limitation": (
            "Fifteen studies is too few to claim a detection rate for a new case. "
            "These numbers describe what the check did on the studies it was built "
            "against. The T1/T1ce swap is not detectable by this method in "
            "principle, not merely unmeasured: the two differ only where contrast "
            "enhances."
        ),
        "studies": per_study,
    }

    Path(args.out).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"\n{len(per_study)} studies -> {args.out}")
    print(f"correct assignments flagged: {len(correct_flagged)} / {len(per_study)}")
    print(f"single-pair swaps caught   : {sum(caught.values())} / {swap_total}")
    for pair, count in sorted(caught.items(), key=lambda kv: -kv[1]):
        print(f"  {pair[0]:5} <-> {pair[1]:5}  {count}/{len(per_study)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
