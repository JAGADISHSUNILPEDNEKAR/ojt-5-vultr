"""The paper's tables from the confirmatory analysis's results (DD-28).

It reads the driver's results file (`confirmatory_analysis.run`) only after its manifest verifies it, and renders:
- H1: per region, mean d, HL(d) with its 95% CI, the Wilcoxon p and the Holm p;
- H2 (M3 vs M0), and M3 vs M1 labelled "no decision rule": per region, the clean non-inferiority difference in Dice
  points with its CI and conclusion, the worst-decile gain with its CI, and the p-value or what blocks it;
- H3: per detector, AURC against entropy's, the difference with its CI, and the p-value or what blocks it;
- tier 2: per contrast, the Holm family size and how many primary tests have p_Holm < 0.05 (the full rows go to CSV);
- descriptive: calibration (ECE) per arm and region; ET presence per arm.
Every table carries the results' claim status. Unless claims are allowed, each is headed "NO CLAIM", and so are the
hypotheses' verdicts. Values are formatted for reading. The CSVs keep them unrounded. No case ID is read or written.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from ml.eval import table_integrity
from ml.eval.confirmatory_analysis import NO_CLAIM


class ResultsIntegrityError(ValueError):
    """The results file is missing, unverifiable or altered; nothing is rendered."""


def read_results(path) -> tuple[dict, dict]:
    path = Path(path)
    try:
        data, manifest = path.read_bytes(), json.loads(table_integrity.manifest_path(path).read_text())
    except (OSError, ValueError) as exc:
        raise ResultsIntegrityError(f"{path.name}: missing or unreadable, or its manifest is ({type(exc).__name__})") from None
    if hashlib.sha256(data).hexdigest() != manifest.get("output_sha256") or manifest.get("analysis") != "confirmatory analysis (DD-24)":
        raise ResultsIntegrityError(f"{path.name}: does not match its manifest; nothing is rendered")
    return json.loads(data), manifest


def _f(x, nd: int = 3) -> str:
    return "—" if x is None else f"{x:.{nd}f}"


def _ci(lo, hi, nd: int = 3) -> str:
    return "—" if lo is None or hi is None else f"[{lo:.{nd}f}, {hi:.{nd}f}]"


def _p(p, status) -> str:
    return f"{p:.4f}" if p is not None else f"blocked ({status})" if status else "—"


def h1_table(h1: dict) -> pd.DataFrame:
    return pd.DataFrame([{"Region": r["region"], "n": r["n"], "mean d": _f(r["mean_d"]), "HL(d) [95% CI]": f"{_f(r['hodges_lehmann_d'])} {_ci(r['hl_ci_low'], r['hl_ci_high'])}",
                          "p (Wilcoxon)": _p(r["p_wilcoxon"], r.get("p_status")), "p (Holm, 3)": _f(r["p_holm"], 4)} for r in h1["rows"]])


def h2_table(h2: dict) -> pd.DataFrame:
    return pd.DataFrame([{"Region": r["region"], "n": r["n"],
                          "Clean difference, Dice points [95% CI]": f"{_f(r['ni_mean_difference_points'], 2)} {_ci(r['ni_ci_low'], r['ni_ci_high'], 2)}",
                          "Non-inferiority (margin −1.0)": r["ni_conclusion"],
                          "Worst-decile gain [95% CI]": f"{_f(r['worst_decile_gain'])} {_ci(r['wd_ci_low'], r['wd_ci_high'])}",
                          "p (worst decile)": _p(r["p_worst_decile"], r.get("p_status"))} for r in h2["rows"]])


def h3_table(h3: dict) -> pd.DataFrame:
    return pd.DataFrame([{"Detector": r["detector"], "n patients": r["n_patients"], "AURC (detector)": _f(r["aurc_detector"], 4),
                          "AURC (entropy)": _f(r["aurc_baseline"], 4),
                          "Difference, entropy − detector [95% CI]": f"{_f(r['aurc_difference'], 4)} {_ci(r['ci_low'], r['ci_high'], 4)}",
                          "p": _p(r["p_value"], r.get("p_status"))} for r in h3["rows"]])


def tier2_summary(tier2: dict) -> pd.DataFrame:
    rows = []
    for name, records in tier2.items():
        df = pd.DataFrame(records)
        prim = df[df["primary"]]
        rows.append({"Contrast": name.replace("_", " "), "Holm family": int(df["holm_family_size"].iloc[0]),
                     "Primary tests with p_Holm < 0.05": int((prim["p_holm_primary"].fillna(1.0) < 0.05).sum()),
                     "Exploratory rows (no correction)": int((~df["primary"] & (df["condition_id"] != "clean")).sum())})
    return pd.DataFrame(rows)


def calibration_table(cal: dict) -> pd.DataFrame:
    return pd.DataFrame([{"Model": arm, "Region": r, "n": v["n_patients"], "ECE [95% CI]": f"{_f(v['mean_ece'], 4)} {_ci(v['ci_low'], v['ci_high'], 4)}"}
                         for arm, regions in cal.items() for r, v in regions.items()])


def et_presence_table(rows: list) -> pd.DataFrame:
    return pd.DataFrame([{"Model": r["model_id"], "n": r["n"], "TP / FN / FP / TN": f"{r['tp']} / {r['fn']} / {r['fp']} / {r['tn']}",
                          "Sensitivity [95% CI]": f"{_f(r['sensitivity'])} {_ci(*(r['sensitivity_ci'] or (None, None)))}",
                          "Specificity [95% CI]": f"{_f(r['specificity'])} {_ci(*(r['specificity_ci'] or (None, None)))}",
                          "AUROC (predicted ET volume)": _f(r["auroc_predicted_et_volume"]) if r["auroc_predicted_et_volume"] is not None else f"withheld ({r['auroc_status']})"}
                         for r in rows])


def _verdict(result: dict, claims: bool) -> str:
    if not claims:
        return f"Verdict withheld: {NO_CLAIM}."
    if result.get("supported") is None:
        return f"Not decidable yet: {result.get('blocked_by') or result.get('per_region_partial_claims') or 'a p-value is blocked'}."
    return f"Supported: {result['supported']}."


def render(res: dict) -> dict:
    """{name: (title, DataFrame)} and the Markdown text."""
    claims = res["claims"] == "allowed"
    banner = "" if claims else "**NO CLAIM** — "
    t1 = res["tier1"]
    tables = {}
    if "H1" in t1:
        tables["h1"] = (f"{banner}H1 (M0, seeds {t1['H1']['seeds']}). {_verdict(t1['H1'], claims)}", h1_table(t1["H1"]))
    if "H2" in t1:
        tables["h2"] = (f"{banner}H2: M3 vs M0 (seeds {t1['H2']['seeds']}). {_verdict(t1['H2'], claims)}", h2_table(t1["H2"]))
    if "M3_vs_M1" in t1:
        tables["m3_vs_m1"] = (f"{banner}M3 vs M1 (seeds {t1['M3_vs_M1']['seeds']}): {t1['M3_vs_M1']['role']}", h2_table(t1["M3_vs_M1"]))
    if "H3" in t1:
        tables["h3"] = (f"{banner}H3 (M0 seed 0). {_verdict(t1['H3'], claims)}", h3_table(t1["H3"]))
    if res["tier2"]:
        tables["tier2"] = (f"{banner}Tier 2: per-condition tests, Holm within each contrast", tier2_summary(res["tier2"]))
    if res["descriptive"].get("calibration"):
        tables["calibration"] = (f"{banner}Calibration, clean condition (descriptive, EVAL-1 Q5)", calibration_table(res["descriptive"]["calibration"]))
    if res["descriptive"].get("et_presence"):
        tables["et_presence"] = (f"{banner}ET presence, clean condition, seed 0 (descriptive, EVAL-1 Q6)", et_presence_table(res["descriptive"]["et_presence"]))
    lines = [f"Claims: {res['claims']}.", ""]
    for title, df in tables.values():
        lines += [f"### {title}", "", _markdown(df), ""]
    if res.get("not_estimable"):
        lines += ["### Not estimable", ""] + [f"- {e['analysis']}: {e['reason']}" for e in res["not_estimable"]] + [""]
    return {"tables": tables, "markdown": "\n".join(lines)}


def _markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(out)


def write(results_path, out_dir) -> dict:
    """Render, then write paper_tables.md and the tier-2 rows as CSV, each a verified pair citing the results' hash."""
    res, manifest = read_results(results_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md, csv = out_dir / "paper_tables.md", out_dir / "tier2_rows.csv"
    for p in (md, csv):
        table_integrity.refuse_existing(p)
    rendered = render(res)
    cite = {"results_sha256": manifest["output_sha256"], "claims": res["claims"], "renderer": "paper_tables (DD-28)"}
    table_integrity.write_table_with_manifest(md, rendered["markdown"].encode(), cite)
    rows = pd.concat([pd.DataFrame(v).assign(contrast=k) for k, v in res["tier2"].items()], ignore_index=True) if res["tier2"] else pd.DataFrame()
    table_integrity.write_table_with_manifest(csv, table_integrity.table_bytes(rows), cite)
    return rendered
