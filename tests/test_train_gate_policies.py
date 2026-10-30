"""CODE-2 version 3: the confirmatory gate requires the recipe, the run policies, the approved epoch budget and the
approved seeds; malformed register entries become blockers (synthetic register states; no case data)."""
import dataclasses

import pytest

from ml.eval import protocol
from ml.train import config as rc, recipe, trainer

E = 30
REG_1_TO_4 = ("epoch_budget", "training_seeds", "worker_seeding", "test_access_control")
POLICIES = ("training_recipe", "run_invalidation_criteria", "retry_policy", "compute_logging", "artifact_retention")
ALL = REG_1_TO_4 + POLICIES
REG6_HASH = "d5afd0b2b16944fe744ef477099cce6ebc1edd1484779f49eba4c4a67fae5a6b"


@pytest.fixture
def register(monkeypatch):
    """Set the nine common keys' states independently of the real register's current state."""
    def set_state(approved=ALL, values=None, statuses=None, drop=()):
        table = dict(protocol.PARAMS_BY_KEY)
        values = {"epoch_budget": E, **(values or {})}
        for k in ALL:
            p = table[k]
            status = protocol.STATUS_APPROVED if k in approved else protocol.STATUS_PROPOSED_HERE
            table[k] = dataclasses.replace(p, status=(statuses or {}).get(k, status), value=values.get(k, p.value))
        for k in drop:
            table.pop(k)
        monkeypatch.setattr(protocol, "PARAMS_BY_KEY", table)
    return set_state


def gate(arm="M0", seed=0, epochs=E):
    return rc.RunConfig(arm, seed, "confirmatory", epochs=epochs).blockers()


def test_the_code_recipe_is_the_one_reg6_names():
    assert rc.recipe_sha256() == REG6_HASH
    assert REG6_HASH in protocol.PARAMS_BY_KEY["training_recipe"].value


@pytest.mark.parametrize("missing", ALL)
def test_each_required_approval_is_required(register, missing):
    register(approved=[k for k in ALL if k != missing])
    with pytest.raises(rc.ConfirmatoryBlocked, match=missing):
        rc.RunConfig("M0", 0, "confirmatory", epochs=E).require_confirmatory_ready()


@pytest.mark.parametrize("arm, seed", [("M0", 0), ("M0", 1), ("M0", 2), ("M1", 0)])
def test_all_required_approvals_pass(register, arm, seed):
    register()
    assert gate(arm, seed) == []


@pytest.mark.parametrize("key", POLICIES)
def test_a_policy_or_recipe_key_missing_from_the_register_is_an_actionable_blocker(register, key):
    register(drop=(key,))
    assert f"{key} is not in the register" in gate()


def test_an_approved_recipe_naming_another_hash_refuses(register):
    register(values={"training_recipe": protocol.PARAMS_BY_KEY["training_recipe"].value.replace(REG6_HASH, "0" * 64)})
    assert any("not the approved training_recipe" in b for b in gate())


def test_recipe_content_changed_after_approval_refuses(register, monkeypatch):
    register()
    drifted = recipe.as_dict()
    drifted["optim"] = {**drifted["optim"], "batch_size": 2}
    monkeypatch.setattr(recipe, "as_dict", lambda: drifted)
    assert any("not the approved training_recipe" in b for b in gate())


def test_unplanned_or_unapproved_seeds_refuse(register):
    register()
    assert "seed 1 is not a planned seed for M1 (0,)" in gate("M1", 1)
    register(values={"training_seeds": (0, 1)})
    assert "seed 2 is not in the approved training_seeds (0, 1)" in gate("M0", 2)


def test_a_wrong_epoch_count_refuses_at_the_gate(register):
    register()
    assert f"epochs {E - 1} is not the approved epoch budget ({E})" in gate(epochs=E - 1)


def test_a_direct_trainer_call_cannot_bypass_the_budget(register, tmp_path):
    register()
    with pytest.raises(rc.ConfirmatoryBlocked, match="not the approved epoch budget"):
        trainer.train(rc.RunConfig("M0", 0, "confirmatory", epochs=E - 1), run_dir=tmp_path / "run", train_dataset=None)
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("state, message", [
    ({"statuses": {"retry_policy": "bogus"}}, "retry_policy has an invalid status 'bogus'"),
    ({"values": {"compute_logging": None}}, "compute_logging is approved without a value"),
    ({"values": {"training_recipe": None}}, "training_recipe is approved without a value"),
    ({"values": {"training_seeds": "0,1,2"}}, "training_seeds is approved but is not a list of whole numbers"),
    ({"values": {"epoch_budget": "30 epochs"}}, "epoch_budget is approved but is not a positive whole number"),
])
def test_malformed_entries_fail_closed_with_actionable_blockers(register, state, message):
    register(**state)
    assert message in gate()
    with pytest.raises(rc.ConfirmatoryBlocked):
        rc.RunConfig("M0", 0, "confirmatory", epochs=E).require_confirmatory_ready()


def test_m3_remains_blocked_and_development_runs_are_unaffected(register):
    register()
    assert any("S10" in b for b in gate("M3", 0))
    rc.RunConfig("M0", 0, "development", epochs=2).require_confirmatory_ready()
