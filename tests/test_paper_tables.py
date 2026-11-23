"""The paper's tables from the driver's results (DD-28). Synthetic tables only."""
import json

import pandas as pd
import pytest

from ml.eval import confirmatory_analysis as ca
from ml.eval import paper_tables as pt
from ml.eval import table_integrity
from tests.test_confirmatory_analysis import FAST, _index


@pytest.fixture
def results(tmp_path):
    out = tmp_path / "results.json"
    ca.run(_index(tmp_path), out, n_resamples=FAST)
    return out


def test_every_table_is_rendered_and_headed_no_claim(results, tmp_path):
    rendered = pt.write(results, tmp_path / "paper")
    md = (tmp_path / "paper" / "paper_tables.md").read_text()
    assert set(rendered["tables"]) == {"h1", "h2", "m3_vs_m1", "h3", "tier2", "calibration", "et_presence"}
    titles = [t for t, _ in rendered["tables"].values()]
    assert all(t.startswith("**NO CLAIM**") for t in titles) and md.count("Verdict withheld") == 3
    assert "no decision rule" in rendered["tables"]["m3_vs_m1"][0]
    h1 = rendered["tables"]["h1"][1]
    assert list(h1["Region"]) == ["WT", "TC", "ET"] and all("[" in v for v in h1["HL(d) [95% CI]"])
    assert all(v.startswith("blocked (") for v in rendered["tables"]["h3"][1]["p"])  # B waits for G1-EVAL-B
    tier2 = rendered["tables"]["tier2"][1]
    assert set(tier2["Holm family"]) == {69} and len(tier2) == 3
    assert "SYN-" not in md
    rows = pd.read_csv(tmp_path / "paper" / "tier2_rows.csv")
    tier2_json = json.loads(results.read_text())["tier2"]
    assert len(rows) == sum(len(v) for v in tier2_json.values()) and set(rows["contrast"]) == set(tier2_json)
    cite = json.loads(table_integrity.manifest_path(tmp_path / "paper" / "paper_tables.md").read_text())
    assert cite["results_sha256"] == json.loads(table_integrity.manifest_path(results).read_text())["output_sha256"]
    with pytest.raises(Exception, match="exists"):
        pt.write(results, tmp_path / "paper")


def test_a_verdict_is_shown_only_when_claims_are_allowed(results):
    res, _ = pt.read_results(results)
    res["claims"] = "allowed"
    res["tier1"]["H2"]["supported"] = True
    rendered = pt.render(res)
    assert rendered["tables"]["h2"][0].startswith("H2: M3 vs M0") and "Supported: True." in rendered["tables"]["h2"][0]
    assert "Not decidable yet" in rendered["tables"]["h3"][0]  # its p-value is still blocked


def test_an_altered_results_file_is_never_rendered(results, tmp_path):
    results.write_bytes(results.read_bytes().replace(b'"claims"', b'"claimz"'))
    with pytest.raises(pt.ResultsIntegrityError, match="does not match"):
        pt.write(results, tmp_path / "x")
    with pytest.raises(pt.ResultsIntegrityError, match="missing"):
        pt.read_results(tmp_path / "nothing.json")


def test_nothing_is_written_when_either_output_already_exists(results, tmp_path):
    out = tmp_path / "partial"
    out.mkdir()
    (out / "tier2_rows.csv").write_text("x")
    with pytest.raises(Exception, match="exists"):
        pt.write(results, out)
    assert not (out / "paper_tables.md").exists()
