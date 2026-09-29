"""No fabricated tumour-type prediction can reach a user. Ever.

Segmentation has a legitimate mock backend: a synthetic mask is a smooth
geometric blob that a viewer recognises as fake on sight, and the UI labels it
"Synthetic demo" besides. Classification has no such affordance. A fabricated
"Glioma — 94%" renders exactly like a real one, and no amount of labelling
elsewhere on the page undoes a number a reader has already absorbed.

So the classifier has **two** states and no third: a trained model produced
this, or nothing was produced. This file asserts that the third state is
unreachable — through the factory, through configuration, and through the API
response shape.

``test_classification_model.py`` covers the loader's refusals in isolation.
What is tested here is the whole path: what a *server* does when pointed at a
fixture, and what its API then says.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from app.core.config import Settings  # noqa: E402
from app.inference.classification.factory import build_classification_service  # noqa: E402
from app.inference.classification.unavailable import (  # noqa: E402
    ClassifierUnavailableError,
    UnavailableClassificationService,
)
from tests.conftest import create_ready_case_files, wait_for_job  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = Path(__file__).resolve().parents[1]

# Every module that can contribute to a served classification payload.
PRODUCTION_CLASSIFICATION_SOURCES = sorted(
    (BACKEND_ROOT / "app" / "inference" / "classification").glob("*.py")
) + [
    BACKEND_ROOT / "app" / "schemas" / "classification.py",
    BACKEND_ROOT / "app" / "services" / "result_service.py",
    BACKEND_ROOT / "app" / "services" / "job_queue.py",
]


@pytest.fixture
def fixture_checkpoint(tmp_path) -> Path:
    """A structurally perfect checkpoint that self-identifies as a fixture."""
    import sys

    sys.path.insert(0, str(BACKEND_ROOT / "scripts"))
    from make_synthetic_classifier_checkpoint import build_payload

    path = tmp_path / "fixture.pth"
    torch.save(build_payload(seed=0), path)
    return path


def settings_for(checkpoint: Path | None, *, enabled: bool = True, **overrides) -> Settings:
    return Settings(
        classifier_enabled=enabled,
        classifier_model_path=str(checkpoint) if checkpoint else None,
        **overrides,
    )


# ── The factory ──────────────────────────────────────────────────────────────


def test_a_fixture_checkpoint_yields_an_unavailable_service_not_a_classifier(
    fixture_checkpoint,
):
    """The realistic accident: someone points CLASSIFIER_MODEL_PATH at the
    file the test suite generates. The server must come up classifying
    nothing, not come up classifying nonsense."""
    service = build_classification_service(settings_for(fixture_checkpoint))

    assert isinstance(service, UnavailableClassificationService)
    assert service.available is False
    assert service.model_loaded is False
    assert service.classifier_source == "unavailable"

    with pytest.raises(ClassifierUnavailableError):
        service.classify(
            case_dir=Path("/nonexistent"),
            segmentation_path=Path("/nonexistent/seg.nii.gz"),
            case_id="whatever",
        )


def test_the_fixture_refusal_reason_reaches_the_operator_without_a_path(
    fixture_checkpoint,
):
    """The client-facing reason must not leak the filesystem; the operator
    detail must still name the problem."""
    service = build_classification_service(settings_for(fixture_checkpoint))
    assert str(fixture_checkpoint) not in service.reason
    assert "/" not in service.reason
    assert service.detail != service.reason
    assert "could not be loaded" in service.detail.lower()


def test_the_factory_never_returns_a_mock_or_synthetic_classifier():
    """Across every configuration the factory accepts, the returned service is
    either the real trained one or the unavailable one."""
    from app.inference.classification.service import TumourTypeClassificationService

    configurations = [
        settings_for(None),
        settings_for(None, enabled=False),
        settings_for(Path("/does/not/exist.pth")),
    ]
    for settings in configurations:
        service = build_classification_service(settings)
        assert isinstance(
            service, (UnavailableClassificationService, TumourTypeClassificationService)
        ), type(service)
        assert getattr(service, "synthetic", False) is False
        if not isinstance(service, TumourTypeClassificationService):
            assert service.available is False


def test_there_is_no_mock_classification_service_in_the_package():
    """A MockClassificationService would be one import away from production."""
    import pkgutil

    import app.inference.classification as package

    for module_info in pkgutil.iter_modules(package.__path__):
        module = __import__(
            f"app.inference.classification.{module_info.name}", fromlist=["*"]
        )
        for name in dir(module):
            assert not re.match(r"^(Mock|Fake|Dummy|Stub|Demo)\w*Classif", name), (
                f"{module_info.name}.{name} looks like a mock classifier"
            )


# ── The configuration surface ────────────────────────────────────────────────


def test_no_setting_can_switch_the_classifier_into_a_synthetic_mode():
    """INFERENCE_BACKEND=mock exists for segmentation. There is deliberately
    no classifier equivalent, and this asserts none was added."""
    fields = Settings.model_fields
    classifier_fields = {name for name in fields if "classifier" in name}
    assert classifier_fields, "the classifier settings disappeared"
    for name in classifier_fields:
        assert not re.search(r"mock|synthetic|fake|demo|stub", name), name

    # And the one escape hatch that does exist is not reachable from config.
    assert "classifier_allow_synthetic_fixture" not in fields
    assert "allow_synthetic_fixture" not in fields


def test_the_factory_never_passes_the_fixture_escape_hatch():
    """`allow_synthetic_fixture` exists for the test suite. If the factory
    ever sets it, every guarantee in this file evaporates."""
    source = (
        BACKEND_ROOT / "app" / "inference" / "classification" / "factory.py"
    ).read_text(encoding="utf-8")
    assert "allow_synthetic_fixture" not in source, (
        "the factory references the fixture escape hatch"
    )


def test_mock_segmentation_mode_still_produces_no_classification(client, tmp_path):
    """The default test server runs INFERENCE_BACKEND=mock. Even then — with a
    synthetic segmentation on screen — no tumour type may be asserted."""
    files = create_ready_case_files(client, tmp_path)
    response = client.post("/api/v1/predict", files=files)
    assert response.status_code == 202
    job = wait_for_job(client, response.json()["job_id"])
    result = client.get(f"/api/v1/results/{job['result_id']}").json()

    classification = result["classification"]
    assert classification["status"] == "not_available"
    assert classification["prediction"] is None
    assert classification["provenance"] is None
    assert classification["message"]


# ── The response shape ───────────────────────────────────────────────────────


def test_an_unavailable_classifier_response_contains_no_class_name_or_number(
    client, tmp_path
):
    """The negative assertion that matters: nothing in the payload can be read
    as a tumour type with a confidence."""
    files = create_ready_case_files(client, tmp_path)
    response = client.post("/api/v1/predict", files=files)
    job = wait_for_job(client, response.json()["job_id"])
    classification = client.get(
        f"/api/v1/results/{job['result_id']}/classification"
    ).json()

    assert classification["status"] == "not_available"
    assert classification["prediction"] is None

    # The three class names may appear in the *task description* and in the
    # not_implemented reasons, but never attached to a number.
    rendered = str(classification)
    for class_name in ("Glioma", "Meningioma", "Pituitary"):
        for match in re.finditer(re.escape(class_name), rendered, re.IGNORECASE):
            window = rendered[match.end() : match.end() + 40]
            assert not re.search(r"[:\-—]?\s*\d+(\.\d+)?\s*%", window), (
                f"a percentage follows {class_name!r} in an unavailable "
                f"classification: ...{rendered[match.start():match.end() + 40]}..."
            )


def test_no_production_source_contains_a_hardcoded_class_probability():
    """A literal like `"confidence": 0.94` in a served module is the shape a
    fabricated prediction takes. Documented example payloads live in docs/,
    not in code that runs."""
    suspicious = re.compile(
        r"(confidence|probability)\"?\s*[:=]\s*0\.\d+", re.IGNORECASE
    )
    for path in PRODUCTION_CLASSIFICATION_SOURCES:
        if not path.is_file():
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            stripped = line.strip()
            # Field declarations with validation bounds are not values.
            if "Field(" in line or stripped.startswith(("#", "*", '"""')):
                continue
            assert not suspicious.search(line), (
                f"{path.relative_to(REPO_ROOT)}:{number} assigns a literal "
                f"confidence: {stripped}"
            )


def test_a_completed_status_is_only_ever_written_by_the_real_service():
    """Grep the served modules for who can emit status 'completed'. Only the
    trained service may; every other writer emits a non-completed status."""
    writers = []
    for path in PRODUCTION_CLASSIFICATION_SOURCES:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        if re.search(r'"status"\s*:\s*"completed"', text):
            writers.append(path.name)
    assert writers == ["service.py"], (
        f"modules other than the trained classifier emit status 'completed': "
        f"{writers}"
    )


def test_the_unavailable_service_describes_itself_without_a_prediction():
    service = UnavailableClassificationService()
    described = service.describe()
    assert described["model_loaded"] is False
    assert described["model_version"] is None
    assert described["checkpoint_id"] is None
    assert described["who_grade"] == "not_implemented"
    assert described["benign_malignant"] == "not_implemented"
    assert "prediction" not in described
    assert "confidence" not in str(described).lower()
