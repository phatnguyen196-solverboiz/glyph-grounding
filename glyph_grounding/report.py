"""Render a standalone offline browser report from recorded predictions."""

import json
from pathlib import Path


def write_report(results: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).with_name("report_template.html").read_text(encoding="utf-8")
    embedded = json.dumps(results, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    path.write_text(source.replace("__GLYPH_RESULTS__", embedded), encoding="utf-8")
