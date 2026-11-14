"""The fixed §7.14 and §7.17 sentences in the UI match the server constants."""

from pathlib import Path

import pytest

from app.dicom.contract import DISCLAIMER_PREFIX, DISCLAIMER_REST, DISPLAY_CALIBRATION_NOTE

ROOT = Path(__file__).resolve().parents[2]
COPY = ROOT / "frontend" / "src" / "lib" / "dicomCopy.ts"


def test_frontend_copy_matches_the_contract() -> None:
    if not COPY.is_file():
        pytest.skip("frontend source tree is not present in deployment environment")
    text = COPY.read_text(encoding="utf-8")
    assert DISCLAIMER_PREFIX in text
    assert DISCLAIMER_REST in text
    assert DISPLAY_CALIBRATION_NOTE in text
    viewer = (ROOT / "frontend" / "src" / "components" / "viewer" / "ViewerDisclaimer.tsx").read_text(
        encoding="utf-8"
    )
    assert "DISPLAY_CALIBRATION_NOTE" in viewer
