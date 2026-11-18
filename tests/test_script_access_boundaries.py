"""Item 20G (F-2): alternate entry points cannot read locked or unmapped cases.

The confirmatory pipeline's readers live in `ml/` and are covered by
tests/test_confirmatory_partition.py. This file covers the backend maintenance
scripts that also read BraTS-layout NIfTI. All identifiers are synthetic
(BraTS2021_9xxxx is outside the real 1,251-case pool) and every image read is
intercepted, so no case data is touched.
"""

import importlib.util
import re
import sys
from pathlib import Path

import pytest

from ml.eval import runs
from ml.eval.caselists import case_list_sha256

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "backend" / "scripts"
LOCKED = [f"BraTS2021_{i:05d}" for i in range(90001, 90006)]
TRAIN = [f"BraTS2021_{i:05d}" for i in range(90101, 90104)]
READS_CASE_DATA = re.compile(r"\bnib\.load\(|\bnibabel\.load\(|\.get_fdata\(|\.dataobj\b|\bsitk\.ReadImage\(")
# Readers allowed without their own guard call, each with the reason it is safe.
LIBRARY_ONLY = {"notebook_reference.py": "library with no entry point; its one caller, notebook_parity_check.py, guards real cases",
                "validate_preprocessing_template.py": "reads only the SRI24 templates (non-patient) and its own synthetic subjects; no case data (Item 20)"}


@pytest.fixture
def locked_env(monkeypatch, tmp_path):
    monkeypatch.setattr(runs, "LOCKED_TEST_N", len(LOCKED))
    monkeypatch.setattr(runs, "LOCKED_TEST_SHA256", case_list_sha256(LOCKED))
    csv_path = tmp_path / "locked.csv"
    csv_path.write_text("case_id\n" + "\n".join(LOCKED) + "\n")
    monkeypatch.setenv(runs.LOCKED_LIST_ENV, str(csv_path))
    monkeypatch.setenv("PAPER_ACCESS_LOG_DIR", str(tmp_path / "logs"))
    return tmp_path


@pytest.fixture
def no_image_reads(monkeypatch):
    import nibabel

    def refuse(*_args, **_kwargs):
        raise AssertionError("an image was read")

    monkeypatch.setattr(nibabel, "load", refuse)


def _load(name: str):
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(f"_item20g_{name}", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _case_dirs(root: Path, ids, suffix=".nii.gz", mods=("t1", "t1ce", "t2", "flair")):
    for cid in ids:
        d = root / cid
        d.mkdir(parents=True)
        for m in mods:
            (d / f"{cid}_{m}{suffix}").write_bytes(b"not an image")


# -- static: every reader outside ml/ that is not library-only calls a guard -------------------

def test_every_backend_script_that_reads_case_data_calls_a_guard():
    readers = [p for p in SCRIPTS.glob("*.py") if READS_CASE_DATA.search(p.read_text())]
    assert readers, "expected the known reference builders and parity check"
    unguarded = [p.name for p in readers
                 if p.name not in LIBRARY_ONLY and "guard_cases(" not in p.read_text() and "check_case_access(" not in p.read_text()]
    assert not unguarded, f"scripts read case data without the guard: {unguarded}"


def test_library_only_reader_is_imported_only_by_the_guarded_parity_check():
    importers = [p for p in list(SCRIPTS.rglob("*.py")) + list((REPO / "backend" / "app").rglob("*.py")) + list((REPO / "ml").rglob("*.py"))
                 if re.search(r"\bimport notebook_reference\b|\bfrom notebook_reference\b", p.read_text())]
    assert [p.name for p in importers] == ["notebook_parity_check.py"]


# -- behavioural: the scripts refuse locked and unmapped cases before any image is read ---------

@pytest.mark.parametrize("case_name, match", [
    (LOCKED[0], "locked test case"),
    ("BraTS-GLI-90001-000", "no verified mapping"),
    ("SITEZ-0001", "no verified mapping"),
])
def test_parity_check_refuses_locked_and_unmapped_real_cases(locked_env, no_image_reads, monkeypatch, case_name, match):
    module = _load("notebook_parity_check")
    case_dir = locked_env / case_name
    case_dir.mkdir()
    monkeypatch.setattr(sys, "argv", ["notebook_parity_check.py", "--case-dir", str(case_dir)])
    with pytest.raises(SystemExit, match=f"access refused \\(notebook_parity_check\\): .*{match}"):
        module.main()


@pytest.mark.parametrize("script", ["build_input_domain_reference", "build_slot_plausibility_reference"])
def test_reference_builders_refuse_a_locked_case_before_reading(locked_env, no_image_reads, monkeypatch, script):
    module = _load(script)
    studies = locked_env / "studies"
    _case_dirs(studies, TRAIN + [LOCKED[1]])
    monkeypatch.setattr(sys, "argv", [f"{script}.py", "--studies", str(studies)])
    with pytest.raises(SystemExit, match=f"access refused \\({script}\\): .*locked test case"):
        module.main()


@pytest.mark.parametrize("script", ["build_input_domain_reference", "build_slot_plausibility_reference"])
def test_reference_builders_proceed_only_after_a_disjoint_decision(locked_env, no_image_reads, monkeypatch, script):
    module = _load(script)
    studies = locked_env / "studies"
    _case_dirs(studies, TRAIN)
    monkeypatch.setattr(sys, "argv", [f"{script}.py", "--studies", str(studies)])
    with pytest.raises(AssertionError, match="an image was read"):  # the guard allowed it; loading began
        module.main()
    log = (locked_env / "logs" / f"{script}.jsonl").read_text()
    assert '"decision": "allowed_disjoint"' in log and "brats2021" not in log.lower()


def test_scripts_refuse_when_no_locked_list_is_configured(no_image_reads, monkeypatch, tmp_path):
    monkeypatch.delenv(runs.LOCKED_LIST_ENV, raising=False)
    monkeypatch.delenv(runs.RESULTS_ROOT_ENV, raising=False)
    monkeypatch.setenv("PAPER_ACCESS_LOG_DIR", str(tmp_path / "logs"))
    module = _load("build_input_domain_reference")
    _case_dirs(tmp_path / "studies", TRAIN)
    monkeypatch.setattr(sys, "argv", ["build_input_domain_reference.py", "--studies", str(tmp_path / "studies")])
    with pytest.raises(SystemExit, match="locked list unavailable"):
        module.main()


def test_template_validation_script_reads_no_case_data_source():
    """The Item 20 template validator may skip the guard only because it never touches case data."""
    text = (SCRIPTS / "validate_preprocessing_template.py").read_text()
    for forbidden in ("BraTS2021_", "PAPER_RESULTS_ROOT", "case_lists", "glob(\"BraTS", "--studies", "--case-dir", "/input/"):
        assert forbidden not in text, forbidden
