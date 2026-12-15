from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.validator import validate_journal


TMP = Path("reports/validator_test")


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def _base_row(i: int) -> dict:
    return {
        "timestamp": f"2026-01-01 00:00:{i:02d}",
        "delay_ms": 50,
        "loss_pct": 0.5,
        "tx_mbps": 50,
        "rx_mbps": 50,
    }


def test_clean_journal_passes() -> None:
    rows = [_base_row(i) for i in range(10)]
    src = TMP / "clean.csv"
    out = TMP / "clean_out.csv"
    rep = TMP / "clean_report.json"
    _write_csv(src, rows)
    code = validate_journal(src, out, 1, rep)
    assert code == 0
    df = pd.read_csv(out)
    assert len(df) == 10
    r = json.loads(rep.read_text(encoding="utf-8"))
    assert r["accepted_rows"] == 10
    assert r["excluded_errors"] == 0
    assert r["excluded_duplicates"] == 0


def test_errors_excluded() -> None:
    rows = [_base_row(i) for i in range(5)]
    rows[2]["delay_ms"] = -10
    rows[3]["loss_pct"] = 150
    src = TMP / "errors.csv"
    out = TMP / "errors_out.csv"
    rep = TMP / "errors_report.json"
    _write_csv(src, rows)
    code = validate_journal(src, out, 1, rep)
    assert code == 0
    df = pd.read_csv(out)
    assert len(df) == 3
    r = json.loads(rep.read_text(encoding="utf-8"))
    assert r["excluded_errors"] == 2


def test_duplicates_removed() -> None:
    rows = [_base_row(i) for i in range(5)]
    rows.append(dict(rows[2]))
    src = TMP / "dups.csv"
    out = TMP / "dups_out.csv"
    rep = TMP / "dups_report.json"
    _write_csv(src, rows)
    code = validate_journal(src, out, 1, rep)
    assert code == 0
    df = pd.read_csv(out)
    assert len(df) == 5
    r = json.loads(rep.read_text(encoding="utf-8"))
    assert r["excluded_duplicates"] == 1


def test_missing_detected() -> None:
    rows = [_base_row(i) for i in [0, 1, 2, 10, 11, 12]]
    src = TMP / "missing.csv"
    out = TMP / "missing_out.csv"
    rep = TMP / "missing_report.json"
    _write_csv(src, rows)
    code = validate_journal(src, out, 1, rep)
    assert code == 0
    df = pd.read_csv(out)
    assert len(df) == 6
    r = json.loads(rep.read_text(encoding="utf-8"))
    assert len(r["missing_raw"]) == 1
    assert r["missing_raw"][0]["duration_seconds"] == 7
    assert len(r["missing_after_cleaning"]) == 1

def test_inf_excluded() -> None:
    rows = [_base_row(i) for i in range(5)]
    rows[2]["delay_ms"] = float("inf")
    rows[3]["loss_pct"] = float("-inf")
    src = TMP / "inf.csv"
    out = TMP / "inf_out.csv"
    rep = TMP / "inf_report.json"
    _write_csv(src, rows)
    code = validate_journal(src, out, 1, rep)
    assert code == 0
    df = pd.read_csv(out)
    assert len(df) == 3
    r = json.loads(rep.read_text(encoding="utf-8"))
    assert r["excluded_errors"] == 2
def test_missing_column_returns_error() -> None:
    src = TMP / "no_col.csv"
    src.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"timestamp": "2026-01-01 00:00:00"}]).to_csv(src, index=False)
    out = TMP / "no_col_out.csv"
    rep = TMP / "no_col_report.json"
    code = validate_journal(src, out, 1, rep)
    assert code == 1
