from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


INTERVAL_SECONDS = 1
DURATION_SECONDS = 60
START_TS = "2026-01-01 00:00:00"


def _base(seed: int, n: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(START_TS, periods=n, freq=f"{INTERVAL_SECONDS}s")
    delay = 50 + rng.normal(0, 5, n)
    loss = np.clip(rng.normal(0.5, 0.2, n), 0, 100)
    tx = np.clip(rng.normal(50, 2, n), 0, None)
    rx = np.clip(rng.normal(50, 2, n), 0, None)
    return pd.DataFrame({
        "timestamp": timestamps,
        "delay_ms": delay,
        "loss_pct": loss,
        "tx_mbps": tx,
        "rx_mbps": rx,
    })


def _write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.3f")


def _episode(start_sec: int, end_sec: int) -> dict:
    base = pd.Timestamp(START_TS)
    start = base + pd.Timedelta(int(start_sec), unit="s")
    end = base + pd.Timedelta(int(end_sec), unit="s")
    return {
        "start": start.strftime("%Y-%m-%d %H:%M:%S"),
        "end": end.strftime("%Y-%m-%d %H:%M:%S"),
    }

def generate_stable(seed: int) -> tuple[pd.DataFrame, dict]:
    df = _base(seed, DURATION_SECONDS)
    return df, {"episodes": [], "missing": []}


def generate_rising_delay(seed: int) -> tuple[pd.DataFrame, dict]:
    df = _base(seed, DURATION_SECONDS)
    rng = np.random.default_rng(seed + 1)
    for i in range(20, 40):
        df.loc[i, "delay_ms"] = 200 + (i - 20) * 15 + rng.normal(0, 5)
    return df, {"episodes": [_episode(20, 40)], "missing": []}


def generate_losses(seed: int) -> tuple[pd.DataFrame, dict]:
    df = _base(seed, DURATION_SECONDS)
    rng = np.random.default_rng(seed + 2)
    for i in range(20, 40):
        df.loc[i, "loss_pct"] = 10 + rng.uniform(0, 10)
    return df, {"episodes": [_episode(20, 40)], "missing": []}


def generate_single_spike(seed: int) -> tuple[pd.DataFrame, dict]:
    df = _base(seed, DURATION_SECONDS)
    df.loc[30, "delay_ms"] = 600
    return df, {"episodes": [], "missing": []}


def generate_missing_seconds(seed: int) -> tuple[pd.DataFrame, dict]:
    df = _base(seed, DURATION_SECONDS)
    mask = ~df.index.isin(range(25, 35))
    df = df[mask].reset_index(drop=True)
    base = pd.Timestamp(START_TS)
    missing = [{
        "start": (base + pd.Timedelta(25, unit="s")).strftime("%Y-%m-%d %H:%M:%S"),
        "end": (base + pd.Timedelta(35, unit="s")).strftime("%Y-%m-%d %H:%M:%S"),
        "duration_seconds": 10,
    }]
    return df, {"episodes": [], "missing": missing}


SCENARIOS = {
    "stable.csv": (generate_stable, 42),
    "rising_delay.csv": (generate_rising_delay, 42),
    "losses.csv": (generate_losses, 42),
    "single_spike.csv": (generate_single_spike, 42),
    "missing_seconds.csv": (generate_missing_seconds, 42),
}

FINAL_SCENARIOS = {
    "stable.csv": (generate_stable, 1234),
    "rising_delay.csv": (generate_rising_delay, 1234),
    "losses.csv": (generate_losses, 1234),
    "single_spike.csv": (generate_single_spike, 1234),
    "missing_seconds.csv": (generate_missing_seconds, 1234),
}


def generate_set(output_dir: Path, scenarios: dict) -> None:
    expected = {}
    for name, (fn, seed) in scenarios.items():
        df, exp = fn(seed)
        _write(df, output_dir / name)
        expected[name] = exp
    (output_dir / "expected_events.json").write_text(
        json.dumps(expected, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    generate_set(Path("data/control"), SCENARIOS)
    generate_set(Path("data/final"), FINAL_SCENARIOS)
    print("Сгенерировано: data/control и data/final")


if __name__ == "__main__":
    main()
