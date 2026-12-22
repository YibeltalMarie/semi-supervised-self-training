"""Builds all tables and figures and refreshes the tables inside the report.

The report holds markers of the form ``<!-- table:NAME -->`` … ``<!-- end -->``. Whatever is
between them is replaced, so no table in the report is ever typed by hand (NFR-REP-2).
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from selftrain.reporting import figures as figs
from selftrain.reporting import tables as tabs
from selftrain.reporting.load import load_runs, rounds_frame

_MARKER = re.compile(r"(<!-- table:(\w+) -->\n).*?(<!-- end -->)", re.DOTALL)


def build_report(results: Path, document: Path) -> None:
    frame = rounds_frame(load_runs(results))
    frame = frame[frame.tier != "test"]
    tables, figures = dict(tabs.CORE_TABLES), dict(figs.CORE_FIGURES)
    if (frame.tier == "extension").any():
        tables |= tabs.EXTENSION_TABLES
        figures |= figs.EXTENSION_FIGURES
    for folder in ("tables", "figures"):
        (results / folder).mkdir(parents=True, exist_ok=True)

    frame.to_csv(results / "tables" / "all_rounds.csv", index=False)
    rendered = {}
    for name, make in tables.items():
        table: pd.DataFrame = make(frame)
        table.to_csv(results / "tables" / f"{name}.csv", index=False)
        rendered[name] = tabs.to_markdown(table)
    for name, draw in figures.items():
        figs.save(draw(frame), results / "figures" / f"{name}.png")
    print(f"Wrote {len(tables)} tables and {len(figures)} figures to {results}")

    if document.exists():
        document.write_text(
            fill_tables(document.read_text(encoding="utf-8"), rendered), encoding="utf-8"
        )
        print(f"Refreshed the tables in {document}")


def fill_tables(text: str, rendered: dict[str, str]) -> str:
    def replace(match: re.Match[str]) -> str:
        name = match[2]
        return f"{match[1]}{rendered[name]}\n{match[3]}" if name in rendered else match[0]

    return _MARKER.sub(replace, text)
