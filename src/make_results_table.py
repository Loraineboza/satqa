from __future__ import annotations

import csv
import json
from pathlib import Path

from src.analyzer import analyze, load_config


CONTROL = Path("data/control")
FINAL = Path("data/final")
OUT = Path("reports/results")
TABLE = Path("tests/results_table.csv")


def _load_expected(base: Path) -> dict:
    return json.loads((base / "expected_events.json").read_text(encoding="utf-8"))


def _bounds_match(found: list, expected: list, tol: int = 5) -> bool:
    if len(found) != len(expected):
        return False
    for f, e in zip(found, expected):
        fs = f["start"]
        fe = f["end"]
        if fs != e["start"] or fe != e["end"]:
            return False
    return True


def main() -> None:
    cfg = load_config(Path("config/config.yaml"))
    rows = []
    for base, label in [(CONTROL, "control"), (FINAL, "final")]:
        expected = _load_expected(base)
        for name, exp in expected.items():
            report = analyze(base / name, cfg, OUT / label / name.replace(".csv", ""))
            ep_ok = _bounds_match(report["episodes"], exp["episodes"])
            miss_ok = len(report["missing"]) == len(exp["missing"])
            status = "ok" if (ep_ok and miss_ok) else "FAIL"
            rows.append({
                "set": label,
                "scenario": name,
                "expected_episodes": len(exp["episodes"]),
                "found_episodes": len(report["episodes"]),
                "expected_missing": len(exp["missing"]),
                "found_missing": len(report["missing"]),
                "episode_bounds_ok": ep_ok,
                "status": status,
            })
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    with TABLE.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Таблица записана: {TABLE}")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
