from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.analyzer import analyze, load_config


CONTROL = Path("data/control")
FINAL = Path("data/final")
OUT = Path("reports/test")


def _load_expected(base: Path) -> dict:
    return json.loads((base / "expected_events.json").read_text(encoding="utf-8"))


def _run(base: Path, name: str) -> dict:
    cfg = load_config(Path("config/config.yaml"))
    return analyze(base / name, cfg, OUT)


@pytest.mark.parametrize("name", [
    "stable.csv",
    "rising_delay.csv",
    "losses.csv",
    "single_spike.csv",
    "missing_seconds.csv",
])
def test_control(name: str) -> None:
    expected = _load_expected(CONTROL)[name]
    report = _run(CONTROL, name)
    assert len(report["episodes"]) == len(expected["episodes"]), (
        f"{name}: episodes {len(report['episodes'])} != {len(expected['episodes'])}"
    )
    assert len(report["missing"]) == len(expected["missing"]), (
        f"{name}: missing {len(report['missing'])} != {len(expected['missing'])}"
    )


@pytest.mark.parametrize("name", [
    "stable.csv",
    "rising_delay.csv",
    "losses.csv",
    "single_spike.csv",
    "missing_seconds.csv",
])
def test_final(name: str) -> None:
    expected = _load_expected(FINAL)[name]
    report = _run(FINAL, name)
    assert len(report["episodes"]) == len(expected["episodes"]), (
        f"{name}: episodes {len(report['episodes'])} != {len(expected['episodes'])}"
    )
    assert len(report["missing"]) == len(expected["missing"]), (
        f"{name}: missing {len(report['missing'])} != {len(expected['missing'])}"
    )
