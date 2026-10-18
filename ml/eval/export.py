"""Write tables and figures with their provenance attached.

Every exported table is written twice — machine-readable CSV and a Markdown
version for the paper draft — and every output is listed in
``manifest.json`` with its evidence class and the SHA-256 of each input it was
computed from.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from ml.eval import METRIC_IMPL_VERSION
from ml.eval.figures import save_figure
from ml.eval.results import InputRegistry, sha256_file


def _cell(value, floatfmt: str) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    if isinstance(value, float):
        return format(value, floatfmt)
    return str(value).replace("|", "\\|").replace("\n", " ")


def markdown_table(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    rule = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(_cell(v, floatfmt) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, rule, *body])


class OutputManifest:
    """Collects every output with the inputs it depends on."""

    def __init__(self, out_dir: Path, registry: InputRegistry, context: dict):
        self.out_dir = Path(out_dir)
        self.registry = registry
        self.context = context
        self.outputs: list[dict] = []

    def _sources(self, sources) -> list[dict]:
        missing = [s for s in sources if s not in self.registry.records]
        if missing:
            raise KeyError(f"sources not registered as inputs: {missing}")
        return [{"file": s, "sha256": self.registry.records[s]["sha256"]} for s in sources]

    def table(self, df: pd.DataFrame, name: str, *, title: str, evidence: str, sources, notes=(), floatfmt=".4f") -> list[Path]:
        out = self.out_dir / "tables"
        out.mkdir(parents=True, exist_ok=True)
        csv_path, md_path = out / f"{name}.csv", out / f"{name}.md"
        df.to_csv(csv_path, index=False)
        src = self._sources(sources)
        lines = [f"### {title}", "", f"**Evidence:** {evidence}", ""]
        lines += [f"- {n}" for n in notes]
        lines += ["", markdown_table(df, floatfmt), "", "Sources: " + "; ".join(f"`{s['file']}` (sha256 `{s['sha256'][:12]}…`)" for s in src) if src else "Sources: none (structure only)", ""]
        md_path.write_text("\n".join(lines))
        self._record(name, "table", [csv_path, md_path], title, evidence, src)
        return [csv_path, md_path]

    def figure(self, fig, name: str, *, title: str, evidence: str, sources) -> list[Path]:
        paths = save_figure(fig, self.out_dir / "figures", name)
        self._record(name, "figure", paths, title, evidence, self._sources(sources))
        return paths

    def _record(self, name, kind, paths, title, evidence, sources):
        self.outputs.append(
            {
                "name": name,
                "kind": kind,
                "title": title,
                "evidence": evidence,
                "files": [{"path": str(p.relative_to(self.out_dir)), "sha256": sha256_file(p)} for p in paths],
                "sources": sources,
            }
        )

    def write(self) -> Path:
        path = self.out_dir / "manifest.json"
        payload = {
            "metric_impl": METRIC_IMPL_VERSION,
            **self.context,
            "inputs": list(self.registry.records.values()),
            "outputs": self.outputs,
        }
        path.write_text(json.dumps(payload, indent=2, default=str))
        return path
