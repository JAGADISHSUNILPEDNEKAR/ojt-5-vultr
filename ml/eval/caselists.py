"""Deterministic case lists and their content hashes (RRD DR-02, DR-03, DR-11, RP-04).

Case lists are kept outside git until the data-use review (RRD DR-08) says
otherwise. What *is* recorded is enough to prove which list was used and to
regenerate it from the dataset's own case IDs: the algorithm, its seed, the
count, and a SHA-256 of a canonical serialisation of the IDs.

The canonical serialisation is: unique IDs, sorted, one per line, UTF-8, with
a trailing newline. Duplicate IDs are an error, never silently merged.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


def _checked_sorted(ids) -> list[str]:
    ids = [str(i) for i in ids]
    duplicates = sorted(i for i, n in Counter(ids).items() if n > 1)
    if duplicates:
        raise ValueError(f"{len(duplicates)} duplicate case ID(s), e.g. {duplicates[:3]}")
    if any(not i.strip() or "\n" in i for i in ids):
        raise ValueError("case IDs must be non-empty single-line strings")
    return sorted(ids)


def canonical_bytes(ids) -> bytes:
    return ("\n".join(_checked_sorted(ids)) + "\n").encode("utf-8")


def case_list_sha256(ids) -> str:
    return hashlib.sha256(canonical_bytes(ids)).hexdigest()


def seeded_split(ids, n_first: int, seed: int) -> tuple[list[str], list[str]]:
    """Sort, shuffle with numpy RandomState(seed), take the first `n_first`.

    This is the legacy notebook's split (§7.2) with an explicit count. Both
    parts are returned sorted.
    """
    ordered = np.array(_checked_sorted(ids))
    if not 0 < n_first < len(ordered):
        raise ValueError(f"n_first must be between 1 and {len(ordered) - 1}")
    np.random.RandomState(seed).shuffle(ordered)
    return sorted(ordered[:n_first].tolist()), sorted(ordered[n_first:].tolist())


def legacy_split(ids, train_fraction: float = 0.8, seed: int = 42) -> tuple[list[str], list[str]]:
    """The legacy run's train / 250-case split: n_train = round(train_fraction × n)."""
    n = len(_checked_sorted(ids))
    return seeded_split(ids, int(round(n * train_fraction)), seed)


def stratified_subset(strata: dict, n: int, seed: int) -> list[str]:
    """`n` IDs drawn proportionally from strata (largest-remainder allocation).

    `strata` maps case ID -> stratum label. Ties in the remainder go to the
    stratum whose label sorts first. Within a stratum, IDs are sorted then
    shuffled with RandomState(seed + stratum index) and the first k taken.
    """
    ids = _checked_sorted(strata)
    if not 0 < n <= len(ids):
        raise ValueError(f"n must be between 1 and {len(ids)}")
    groups: dict[str, list[str]] = {}
    for i in ids:
        groups.setdefault(str(strata[i]), []).append(i)
    labels = sorted(groups)
    quotas = {lab: n * len(groups[lab]) / len(ids) for lab in labels}
    take = {lab: int(np.floor(q)) for lab, q in quotas.items()}
    remainder = n - sum(take.values())
    for lab in sorted(labels, key=lambda lab: (-(quotas[lab] - take[lab]), lab))[:remainder]:
        take[lab] += 1
    chosen: list[str] = []
    for index, lab in enumerate(labels):
        members = np.array(groups[lab])
        np.random.RandomState(seed + index).shuffle(members)
        chosen += members[: take[lab]].tolist()
    return sorted(chosen)


class PartitionError(ValueError):
    """A proposed partition violates an integrity rule; nothing is returned."""


def confirmatory_partition(
    legacy_train,
    legacy_test,
    excluded,
    *,
    holdout_seed: int,
    validation_seed: int,
    n_holdout: int = 250,
    n_validation: int = 151,
) -> dict:
    """The confirmatory partition (S13, approved 2026-10-17; confirmatory_cohort_proposal.md §3).

    1. eligible   = legacy training cases minus `excluded` (exposure-excluded cases)
    2. holdout    = first `n_holdout` of seeded_split(eligible, seed=holdout_seed)
    3. validation = first `n_validation` of seeded_split(legacy_test, seed=validation_seed)
    4. training   = everything else: the non-hold-out legacy training cases
                    (including the excluded ones) plus the non-validation legacy test cases

    Every integrity rule is checked before anything is returned: inputs
    disjoint and duplicate-free; every excluded ID known; the hold-out drawn
    only from eligible cases (so no excluded case and no legacy-250 case can
    enter it); the three outputs pairwise disjoint and together exactly the
    pool. Seeds must be integers: an unresolved (None) seed is refused.
    """
    for name, seed in (("holdout_seed", holdout_seed), ("validation_seed", validation_seed)):
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise PartitionError(f"{name} is unresolved or not an integer")
    train, test, excl = _checked_sorted(legacy_train), _checked_sorted(legacy_test), _checked_sorted(excluded)
    if set(train) & set(test):
        raise PartitionError("legacy training and legacy test lists overlap")
    unknown = set(excl) - set(train) - set(test)
    if unknown:
        raise PartitionError(f"{len(unknown)} excluded ID(s) are not in the pool")
    eligible = sorted(set(train) - set(excl))
    if len(eligible) < n_holdout or len(test) < n_validation:
        raise PartitionError("not enough eligible cases for the requested sizes")
    holdout, _ = seeded_split(eligible, n_holdout, holdout_seed)
    validation, _ = seeded_split(test, n_validation, validation_seed)
    training = sorted((set(train) - set(holdout)) | (set(test) - set(validation)))
    parts = {"holdout": set(holdout), "validation": set(validation), "training": set(training)}
    names = list(parts)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            if parts[a] & parts[b]:
                raise PartitionError(f"{a} and {b} overlap")
    if set().union(*parts.values()) != set(train) | set(test):
        raise PartitionError("the partition does not cover the pool exactly")
    if parts["holdout"] & (set(excl) | set(test)):
        raise PartitionError("the hold-out contains an excluded or legacy-test case")
    return {
        "eligible": eligible,
        "holdout": holdout,
        "validation": validation,
        "training": training,
        "manifests": {
            "eligible": case_list_manifest("holdout_eligible", eligible, algorithm="legacy_train minus excluded", params={"n_excluded": len(excl)}, parent_sha256=case_list_sha256(train)),
            "holdout": case_list_manifest("confirmatory_holdout", holdout, algorithm="seeded_split", params={"seed": holdout_seed, "n_first": n_holdout}, parent_sha256=case_list_sha256(eligible)),
            "validation": case_list_manifest("validation", validation, algorithm="seeded_split", params={"seed": validation_seed, "n_first": n_validation}, parent_sha256=case_list_sha256(test)),
            "training": case_list_manifest("training", training, algorithm="pool minus holdout minus validation", params={}, parent_sha256=case_list_sha256(sorted(set(train) | set(test)))),
        },
    }


def case_list_manifest(name: str, ids, *, algorithm: str, params: dict, parent_sha256: str | None = None) -> dict:
    """What may be committed about a case list: no IDs, only count, hash and recipe."""
    return {
        "name": name,
        "n_cases": len(_checked_sorted(ids)),
        "sha256": case_list_sha256(ids),
        "serialisation": "sorted unique IDs, one per line, UTF-8, trailing newline",
        "algorithm": algorithm,
        "params": params,
        "parent_sha256": parent_sha256,
    }


# -- writing the approved partition (IDs only, outside git) ---------------------

# Parent lists as recorded before the draw (prereg_v1.md §4.1; confirmatory_cohort_proposal.md §3).
LEGACY_TRAIN_SHA256 = "dcfd2fb384f3d34f7dc17c160f096b65a8de1f58f0afbda5de16c4957b1357fa"  # 1,001
LEGACY_TEST_SHA256 = "c8396c22bce4f2fe50bb1d5f02275b7f62bba7ef01e6f411a9f3f760dee8d65e"  # the legacy 250
EXCLUDED_SHA256 = "1f029c73f2fff158d4daba588d9a64d84a4fe388e5084a2555d901feca5ab2a5"  # 7
ELIGIBLE_SHA256 = "d3ee3e82ed49ae3db7bdf9d87b12f5282b6db77459dc4105b10bc97cb3fa4c03"  # 994
LIST_FILES = {"holdout": "confirmatory_holdout.csv", "validation": "validation.csv", "training": "training.csv"}


def read_id_csv(path) -> list[str]:
    """IDs from a one-column CSV headed `case_id` (the Kaggle export's split files)."""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    if not rows or [c.strip() for c in rows[0]] != ["case_id"] or any(len(r) != 1 for r in rows[1:]):
        raise ValueError(f"{path}: expected one column headed 'case_id'")
    return [r[0] for r in rows[1:]]


def write_confirmatory_lists(legacy_train_csv, legacy_test_csv, out_dir, *, expected: dict | None = None) -> dict:
    """Draw the approved S13 partition from ID lists alone and write it outside git.

    Reads only the two legacy ID lists. Refuses unless every parent list hashes
    to its recorded value, the seeds are approved in the protocol register, and
    none of the output files exists yet. Each written file is read back and
    re-hashed. Returns the manifests: counts, hashes and recipe, never IDs.
    """
    from ml.eval import protocol

    expected = expected or {"legacy_train": LEGACY_TRAIN_SHA256, "legacy_test": LEGACY_TEST_SHA256,
                            "excluded": EXCLUDED_SHA256, "eligible": ELIGIBLE_SHA256}
    seeds = {k: protocol.param(k) for k in ("holdout_seed", "validation_split_seed")}
    unapproved = [k for k in (*seeds, "holdout_algorithm", "exposure_excluded_cases") if protocol.review_status(k) != "APPROVED"]
    if unapproved:
        raise PartitionError(f"not approved in the protocol register: {unapproved}")
    train, test = read_id_csv(legacy_train_csv), read_id_csv(legacy_test_csv)
    excluded = list(protocol.param("exposure_excluded_cases"))
    for name, ids in (("legacy_train", train), ("legacy_test", test), ("excluded", excluded)):
        if case_list_sha256(ids) != expected[name]:
            raise PartitionError(f"{name} does not match its recorded SHA-256")
    out_dir = Path(out_dir).expanduser()
    existing = [f for f in LIST_FILES.values() if (out_dir / f).exists()]
    if existing:
        raise PartitionError(f"refusing to overwrite existing case lists: {existing}")
    parts = confirmatory_partition(train, test, excluded, holdout_seed=seeds["holdout_seed"], validation_seed=seeds["validation_split_seed"])
    if parts["manifests"]["eligible"]["sha256"] != expected["eligible"]:
        raise PartitionError("the eligible pool does not match its recorded SHA-256")
    out_dir.mkdir(parents=True, exist_ok=True)
    for part, name in LIST_FILES.items():
        path = out_dir / name
        with open(path, "x", encoding="utf-8", newline="") as fh:  # "x": never overwrite
            fh.write("case_id\n" + canonical_bytes(parts[part]).decode("utf-8"))
        if case_list_sha256(read_id_csv(path)) != parts["manifests"][part]["sha256"]:
            raise PartitionError(f"{name} does not read back to its hash")
    manifests = parts["manifests"]
    for part, name in LIST_FILES.items():
        manifests[part]["file"] = name
    return manifests


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Write the approved confirmatory partition (IDs only) outside git; print hashes only")
    parser.add_argument("--legacy-train", required=True, help="the Kaggle export's train_cases.csv (1,001)")
    parser.add_argument("--legacy-test", required=True, help="the Kaggle export's val_cases.csv (the legacy 250)")
    parser.add_argument("--out-dir", required=True, help="outside the repository, e.g. $PAPER_RESULTS_ROOT/case_lists")
    args = parser.parse_args()
    print(json.dumps(write_confirmatory_lists(args.legacy_train, args.legacy_test, args.out_dir), indent=1))
