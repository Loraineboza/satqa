from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


DEFAULT_CONFIG = {
    "interval_seconds": 1,
    "delay_threshold_ms": 150.0,
    "loss_threshold_pct": 2.0,
    "min_episode_duration_seconds": 3,
}


def load_config(path: Path | None = None) -> dict:
    cfg = dict(DEFAULT_CONFIG)
    if path is None:
        path = Path("config/config.yaml")
    if path.exists():
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        cfg.update(loaded)
    return cfg


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(obj, pd.Timedelta):
        return obj.total_seconds()
    return obj


def find_episodes(df: pd.DataFrame, cfg: dict) -> list[dict]:
    interval = pd.Timedelta(int(cfg["interval_seconds"]), unit="s")
    gap_limit = interval * 1.5
    degraded = (
        (df["delay_ms"] > cfg["delay_threshold_ms"])
        | (df["loss_pct"] > cfg["loss_threshold_pct"])
    )
    bad = df[degraded].sort_values("timestamp").reset_index(drop=True)
    if bad.empty:
        return []

    group_id = (bad["timestamp"].diff() > gap_limit).cumsum()
    episodes = []
    for _, group in bad.groupby(group_id):
        start = group["timestamp"].min()
        end = group["timestamp"].max() + interval
        duration = (end - start).total_seconds()
        if duration < cfg["min_episode_duration_seconds"]:
            continue
        reasons = []
        if (group["delay_ms"] > cfg["delay_threshold_ms"]).any():
            reasons.append("delay")
        if (group["loss_pct"] > cfg["loss_threshold_pct"]).any():
            reasons.append("loss")
        episodes.append({
            "start": start.strftime("%Y-%m-%d %H:%M:%S"),
            "end": end.strftime("%Y-%m-%d %H:%M:%S"),
            "duration_seconds": int(duration),
            "reason": ",".join(reasons),
            "max_delay_ms": float(group["delay_ms"].max()),
            "avg_loss_pct": float(group["loss_pct"].mean()),
        })
    return episodes


def find_missing(df: pd.DataFrame, cfg: dict) -> list[dict]:
    interval = pd.Timedelta(int(cfg["interval_seconds"]), unit="s")
    ts = df["timestamp"].sort_values().reset_index(drop=True)
    if len(ts) < 2:
        return []
    diffs = ts.diff()
    missing = []
    for i in range(1, len(ts)):
        if diffs.iloc[i] > interval * 1.5:
            gap_start = ts.iloc[i - 1] + interval
            gap_end = ts.iloc[i]
            duration = (gap_end - gap_start).total_seconds()
            missing.append({
                "start": gap_start.strftime("%Y-%m-%d %H:%M:%S"),
                "end": gap_end.strftime("%Y-%m-%d %H:%M:%S"),
                "duration_seconds": int(duration),
            })
    return missing

def build_summary(df: pd.DataFrame, cfg: dict, episodes: list, missing: list) -> dict:
    degraded_mask = (
        (df["delay_ms"] > cfg["delay_threshold_ms"])
        | (df["loss_pct"] > cfg["loss_threshold_pct"])
    )
    degraded_samples_ratio = float(degraded_mask.mean() * 100)

    episode_indices = set()
    for e in episodes:
        start = pd.Timestamp(e["start"])
        end = pd.Timestamp(e["end"])
        in_ep = df[(df["timestamp"] >= start) & (df["timestamp"] < end)]
        episode_indices.update(in_ep.index.tolist())
    confirmed_ratio = float(len(episode_indices) / len(df) * 100) if len(df) else 0.0

    return {
        "median_delay_ms": float(df["delay_ms"].median()),
        "p95_delay_ms": float(df["delay_ms"].quantile(0.95)),
        "avg_loss_pct": float(df["loss_pct"].mean()),
        "degraded_samples_ratio_pct": degraded_samples_ratio,
        "confirmed_episodes_time_ratio_pct": confirmed_ratio,
        "episode_count": int(len(episodes)),
        "missing_count": int(len(missing)),
        "measured_rows": int(len(df)),
    }

def write_text_report(path: Path, summary: dict, episodes: list, missing: list) -> None:
    lines = ["=== ОТЧЁТ О КАЧЕСТВЕ СВЯЗИ ===", ""]
    lines.append("Сводка:")
    lines.append(f"  Измерений: {summary['measured_rows']}")
    lines.append(f"  Медианная задержка: {summary['median_delay_ms']:.2f} мс")
    lines.append(f"  95-й процентиль задержки: {summary['p95_delay_ms']:.2f} мс")
    lines.append(f"  Средние потери: {summary['avg_loss_pct']:.2f} %")
    lines.append(f"  Доля измерений выше порога: {summary['degraded_samples_ratio_pct']:.2f} %")
    lines.append(f"  Доля времени в подтверждённых эпизодах: {summary['confirmed_episodes_time_ratio_pct']:.2f} %")
    lines.append("")
    lines.append(f"Эпизоды ухудшения ({len(episodes)}):")
    if not episodes:
        lines.append("  не обнаружены")
    else:
        for e in episodes:
            lines.append(
                f"  {e['start']} — {e['end']} ({e['duration_seconds']} сек, "
                f"причина: {e['reason']}, max delay: {e['max_delay_ms']:.1f} мс, "
                f"avg loss: {e['avg_loss_pct']:.2f} %)"
            )
    lines.append("")
    lines.append(f"Пропуски измерений ({len(missing)}):")
    if not missing:
        lines.append("  не обнаружены")
    else:
        for m in missing:
            lines.append(
                f"  {m['start']} — {m['end']} ({m['duration_seconds']} сек)"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyze(csv_path: Path, cfg: dict, out_dir: Path) -> dict:
    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    episodes = find_episodes(df, cfg)
    missing = find_missing(df, cfg)
    summary = build_summary(df, cfg, episodes, missing)

    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "source": str(csv_path),
        "config": cfg,
        "summary": summary,
        "episodes": episodes,
        "missing": missing,
    }
    report = to_jsonable(report)
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_text_report(out_dir / "report.txt", summary, episodes, missing)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", help="CSV файл")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--out", default="reports")
    args = parser.parse_args()
    cfg = load_config(Path(args.config))
    report = analyze(Path(args.csv), cfg, Path(args.out))
    s = report["summary"]
    print("Анализ завершён:")
    print(f"  Измерений: {s['measured_rows']}")
    print(f"  Эпизодов ухудшения: {s['episode_count']}")
    print(f"  Пропусков измерений: {s['missing_count']}")


if __name__ == "__main__":
    main()
