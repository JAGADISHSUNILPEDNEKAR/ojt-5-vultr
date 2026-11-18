"""Configuration and factory behaviour for the WHO CNS grade model.

The factory is the boundary between "an operator set some environment
variables" and "a model is serving predictions". Three things have to be true
of it and are asserted here:

* it is **portable**: paths come from configuration, never from a hardcoded
  volume on one developer's machine;
* it **never raises**: a misconfigured grade model must not stop a
  segmentation server from starting;
* it **cannot relax the hash gate**: the test-suite override that lets these
  tests run against synthetic checkpoints is not reachable from the factory.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from app.core.config import Settings  # noqa: E402
from app.inference.grade import factory as grade_factory  # noqa: E402
from app.inference.grade.config import GRADE_CONFIG, checkpoint_filename  # noqa: E402
from app.inference.grade.unavailable import UnavailableWhoGradeService  # noqa: E402
from tests.test_who_grade_service import write_checkpoint  # noqa: E402

SEEDS = tuple(GRADE_CONFIG.ensemble.seeds)


def settings(**overrides) -> Settings:
    base = {
        "inference_backend": "mock",
        "environment": "development",
        # The suite's autouse fixture (tests/conftest.py) sets WHO_GRADE_ENABLED=false
        # so a developer .env cannot register a model. These tests are about the
        # enabled feature's gates, so they state that precondition explicitly
        # instead of relying on the production default (Item 20G). Disabled
        # behaviour is tested by passing who_grade_enabled=False.
        "who_grade_enabled": True,
        "classifier_enabled": False,
        "who_grade_checkpoint_20240517": None,
        "who_grade_checkpoint_20240518": None,
        "who_grade_checkpoint_20240519": None,
    }
    base.update(overrides)
    return Settings(**base)


# ── Disabled and unregistered ────────────────────────────────────────────────


def test_the_grade_model_is_off_unless_three_checkpoints_are_configured():
    service = grade_factory.build_who_grade_service(settings())
    assert isinstance(service, UnavailableWhoGradeService)
    assert service.available is False
    assert "No WHO CNS grade model is registered" in service.reason


def test_disabling_the_feature_yields_an_unavailable_service():
    service = grade_factory.build_who_grade_service(settings(who_grade_enabled=False))
    assert isinstance(service, UnavailableWhoGradeService)
    assert "switched off" in service.reason


def test_two_of_three_checkpoints_is_not_a_partial_ensemble_but_unavailable(tmp_path):
    """Serving two of three under the same name would misdescribe the model."""
    paths = {}
    for seed in SEEDS[:2]:
        target = tmp_path / checkpoint_filename(seed)
        write_checkpoint(target, seed)
        paths[seed] = str(target)

    service = grade_factory.build_who_grade_service(
        settings(
            who_grade_checkpoint_20240517=paths.get(SEEDS[0]),
            who_grade_checkpoint_20240518=paths.get(SEEDS[1]),
        )
    )
    assert isinstance(service, UnavailableWhoGradeService)
    assert service.available is False


def test_a_configured_but_absent_checkpoint_yields_unavailable_not_a_crash(tmp_path):
    service = grade_factory.build_who_grade_service(
        settings(
            who_grade_checkpoint_20240517=str(tmp_path / "a.pth"),
            who_grade_checkpoint_20240518=str(tmp_path / "b.pth"),
            who_grade_checkpoint_20240519=str(tmp_path / "c.pth"),
        )
    )
    assert isinstance(service, UnavailableWhoGradeService)
    assert "not present" in service.reason
    # The operator diagnostic names the paths; the client-facing reason does not.
    assert str(tmp_path) in service.detail
    assert str(tmp_path) not in service.reason


def test_a_checkpoint_whose_hash_is_not_the_lock_yields_unavailable(tmp_path):
    """The real gate: synthetic weights at the right paths are still refused."""
    configured = {}
    for seed in SEEDS:
        target = tmp_path / checkpoint_filename(seed)
        write_checkpoint(target, seed)
        configured[f"who_grade_checkpoint_{seed}"] = str(target)

    service = grade_factory.build_who_grade_service(settings(**configured))
    assert isinstance(service, UnavailableWhoGradeService)
    assert service.available is False
    assert "could not be loaded" in service.reason
    assert "/" not in service.reason.replace("tumour-type", "")


# ── The hash gate is not configurable ────────────────────────────────────────


def test_the_factory_never_passes_the_test_suite_hash_override():
    """``expected_sha256`` is a test hook and must stay one.

    If the factory ever threaded it through, an operator could point the
    service at any file and have it accepted, which would make the locked
    digests decorative.
    """
    source = inspect.getsource(grade_factory)
    assert "expected_sha256" in source, "the comment explaining the omission is gone"
    assert "expected_sha256=" not in source


def test_no_setting_can_switch_off_hash_verification():
    fields = set(Settings.model_fields)
    for name in fields:
        lowered = name.lower()
        if "who_grade" in lowered:
            assert "strict" not in lowered
            assert "hash" not in lowered or "checkpoint" in lowered
    assert "who_grade_enabled" in fields
    assert "who_grade_device" in fields
    for seed in SEEDS:
        assert f"who_grade_checkpoint_{seed}" in fields


# ── Portability ──────────────────────────────────────────────────────────────


def test_no_host_specific_path_is_hardcoded_in_the_production_package():
    package = Path(__file__).resolve().parents[1] / "app" / "inference" / "grade"
    for path in package.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "/Volumes/" not in text, f"{path.name} hardcodes a removable volume"
        assert "Extreme SSD" not in text
        assert "/Users/" not in text


def test_the_production_package_does_not_import_the_research_pipeline():
    """``training/`` is not shipped; an import of it would break the container.

    Matched on import STATEMENTS, not on the substring: these modules quote
    ``training/grade/preprocess.py`` in their docstrings on purpose, and a
    naive substring ban would forbid the citation while permitting
    ``importlib.import_module("training.grade.preprocess")``.
    """
    import re

    research_import = re.compile(
        r"^\s*(?:from\s+training[\. ]|import\s+training\b)", re.MULTILINE
    )
    package = Path(__file__).resolve().parents[1] / "app" / "inference" / "grade"
    offenders = [
        path.name
        for path in package.rglob("*.py")
        if research_import.search(path.read_text(encoding="utf-8"))
        or "import_module(\"training" in path.read_text(encoding="utf-8")
    ]
    assert not offenders, f"production imports the research pipeline: {offenders}"


def test_the_settings_expose_the_seeds_as_configuration():
    configured = settings(
        who_grade_checkpoint_20240517="a.pth",
        who_grade_checkpoint_20240518="b.pth",
        who_grade_checkpoint_20240519="c.pth",
    )
    assert configured.who_grade_checkpoints == {
        20240517: "a.pth",
        20240518: "b.pth",
        20240519: "c.pth",
    }
    assert configured.who_grade_registered is True
    assert settings().who_grade_registered is False
