"""Patient-level splitting. Pure functions, no I/O, no h5py.

Separated from ``prepare_dataset.py`` so the leakage guarantees can be tested
directly, by the backend test suite, on a host that has none of the training
dependencies installed. Leakage control is the part of the data pipeline most
worth testing and least worth coupling to a file format.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

SPLIT_FRACTIONS = {"train": 0.60, "val": 0.20, "test": 0.20}
SPLIT_SEED = 20240517


class PatientLeakageError(AssertionError):
    """A split would place one patient's data in more than one partition."""


def stratified_patient_split(
    patient_labels: dict[str, int], seed: int = SPLIT_SEED
) -> dict[str, list[str]]:
    """Split PATIENTS (never slices) into train/val/test, stratified by class.

    Every patient goes to exactly one split, so no slice of a patient seen in
    training can appear in validation or test. Stratification runs inside each
    class bucket independently, which keeps all three classes present in all
    three splits even though the classes are imbalanced.

    Patients are sorted before shuffling so the seed alone determines the
    result — dict iteration order must not be able to change a split.
    """
    rng = np.random.default_rng(seed)
    by_class: dict[int, list[str]] = defaultdict(list)
    for pid, label in patient_labels.items():
        by_class[label].append(pid)

    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for label in sorted(by_class):
        patients = sorted(by_class[label])
        rng.shuffle(patients)
        total = len(patients)
        n_train = int(round(total * SPLIT_FRACTIONS["train"]))
        n_val = int(round(total * SPLIT_FRACTIONS["val"]))
        # Guarantee every split gets at least one patient of this class when
        # the class has enough patients to allow it.
        if total >= 3:
            n_train = min(max(n_train, 1), total - 2)
            n_val = min(max(n_val, 1), total - n_train - 1)
        splits["train"].extend(patients[:n_train])
        splits["val"].extend(patients[n_train : n_train + n_val])
        splits["test"].extend(patients[n_train + n_val :])
    return {name: sorted(members) for name, members in splits.items()}


def assert_no_patient_leakage(splits: dict[str, list[str]]) -> None:
    """Raise ``PatientLeakageError`` if any patient appears in two splits."""
    names = list(splits)
    for i, left_name in enumerate(names):
        for right_name in names[i + 1 :]:
            overlap = set(splits[left_name]) & set(splits[right_name])
            if overlap:
                raise PatientLeakageError(
                    f"{len(overlap)} patient(s) appear in both {left_name} and "
                    f"{right_name}: {sorted(overlap)[:10]}"
                )


def verify_splits(splits: dict[str, list[str]], all_patients: set[str]) -> None:
    """Refuse a split that leaks, loses patients, or leaves a partition empty."""
    assert_no_patient_leakage(splits)
    covered = set().union(*(set(members) for members in splits.values()))
    if covered != all_patients:
        missing = all_patients - covered
        extra = covered - all_patients
        raise PatientLeakageError(
            f"split covers {len(covered)} patients but the dataset has "
            f"{len(all_patients)} (missing {len(missing)}, unknown {len(extra)})"
        )
    for name, members in splits.items():
        if not members:
            raise PatientLeakageError(f"split {name!r} is empty")
