"""Architecture and checkpoint parity for the ported 3D U-Net (ml.train.model).

The independent side is `backend/scripts/notebook_reference.py`, a separate
verbatim transcription of the notebook kept for parity checks. Inputs are
random synthetic tensors only; no case data.
"""

import hashlib
import importlib.util
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from ml.train import model as m
from ml.train import recipe

REPO = Path(__file__).resolve().parents[1]
CHECKPOINT = REPO / "models" / "best_model.pth"


def _reference():
    spec = importlib.util.spec_from_file_location("notebook_reference", REPO / "backend" / "scripts" / "notebook_reference.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["notebook_reference"] = module
    spec.loader.exec_module(module)
    return module


def test_parameter_count_and_channel_schedule_match_the_legacy_model():
    net = m.UNet3D(recipe.MODEL)
    assert m.count_parameters(net) == recipe.LEGACY_PARAMETER_COUNT == 18_774_756
    assert net.channels == [32, 64, 128, 256, 320]


def test_state_dict_matches_the_independent_transcription():
    ref_mod = _reference()
    ours, ref = m.UNet3D(recipe.MODEL), ref_mod.UNet3D(ref_mod.ModelConfig())
    assert {k: tuple(v.shape) for k, v in ours.state_dict().items()} == {k: tuple(v.shape) for k, v in ref.state_dict().items()}


def test_forward_pass_matches_the_independent_transcription():
    ref_mod = _reference()
    torch.manual_seed(0)
    ours = m.UNet3D(recipe.MODEL).eval()
    ref = ref_mod.UNet3D(ref_mod.ModelConfig()).eval()
    ref.load_state_dict(ours.state_dict(), strict=True)
    x = torch.randn(1, 4, 32, 32, 32)  # synthetic noise, divisible by 2^4
    with torch.no_grad():
        assert torch.equal(ours(x), ref(x))


@pytest.mark.skipif(not CHECKPOINT.exists(), reason="legacy checkpoint not present")
def test_legacy_checkpoint_loads_strictly_and_matches_its_fingerprint():
    digest = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    assert digest == recipe.LEGACY_CHECKPOINT_SHA256
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)  # no pickle execution
    assert payload["compat_fingerprint"] == recipe.compat_fingerprint()
    net = m.UNet3D(recipe.MODEL)
    net.load_state_dict(payload["model_state_dict"], strict=True)
    assert m.count_parameters(net) == recipe.LEGACY_PARAMETER_COUNT


@pytest.mark.skipif(not os.environ.get("PAPER_RESULTS_ROOT"), reason="needs PAPER_RESULTS_ROOT (external Kaggle export)")
def test_recipe_matches_the_legacy_run_config():
    path = Path(os.environ["PAPER_RESULTS_ROOT"]).expanduser() / "config.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == recipe.LEGACY_CONFIG_SHA256
    cfg = json.loads(path.read_text())
    listify = lambda d: json.loads(json.dumps(d))  # tuples -> lists, as in the JSON
    assert listify(asdict(recipe.MODEL)) == cfg["model"]
    assert listify(asdict(recipe.PREPROCESSING)) == cfg["preprocessing"]
    assert listify(asdict(recipe.PATCH)) == {k: cfg["patch"][k] for k in asdict(recipe.PATCH)}
    assert listify(asdict(recipe.AUGMENTATION)) == {k: cfg["aug"][k] for k in asdict(recipe.AUGMENTATION)}
    assert listify(asdict(recipe.OPTIM)) == {k: cfg["train"][k] for k in asdict(recipe.OPTIM)}
    # superseded by protocol decisions, so deliberately not part of the recipe
    assert (cfg["train"]["epochs"], cfg["train"]["early_stopping_patience"]) == (30, 10)
    assert "epochs" not in asdict(recipe.OPTIM) and "early_stopping_patience" not in asdict(recipe.OPTIM)
