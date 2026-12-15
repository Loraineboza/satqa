from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd


REQUIRED = ["timestamp", "delay_ms", "loss_pct", "tx_mbps", "rx_mbps"]
NUMERIC = ["delay_ms", "loss_pct", "tx_mbps", "rx_mbps"]


def _row_reason(row: pd.Series) -> str | None:
    for col in ["delay_ms", "tx_mbps", "rx_mbps"]:
        v = row[col]
        if pd.isna(v):
            return f"{col}: пустое или нечисловое"
        if not np.isfinite(v):
            return f"{col}: недопустимое значение"
        if v < 0:
            return f"{col}: отрицательное значение"
    v = row["loss_pct"]
    if pd.isna(v):
        return "loss_pct: пустое или нечисловое"
    if not np.isfinite(v):
        return "loss_pct: недопустимое значение"
    if v < 0 or v > 100:
        return "loss_pct: вне диапазона [0, 100]"
    return None

def validate_journal(input_path: Path, output_path: Path, interval: int, report_path: Path) -> int:
    df = pd.read_csv(input_path)
    missing_cols = [c for c in REQUIRED if c not in df.columns]
    if missing_cols:
        print(f"Отсутствует обязательный столбец: {', '.join(missing_cols)}", file=sys.stderr)
        return 1

    total_rows = len(df)

    ts_all = pd.to_datetime(df["timestamp"], errors="coerce")
    valid_ts = ts_all.dropna().sort_values().drop_duplicates().reset_index(drop=True)

    interval_td = pd.Timedelta(int(interval), unit="s")
    missing_raw = []
    if len(valid_ts) >= 2:
        diffs = valid_ts.diff()
        for i in range(1, len(valid_ts)):
            if diffs.iloc[i] > interval_td * 1.5:
                gap_start = valid_ts.iloc[i - 1] + interval_td
                gap_end = valid_ts.iloc[i]
                duration = (gap_end - gap_start).total_seconds()
                missing_raw.append({
                    "start": gap_start.strftime("%Y-%m-%d %H:%M:%S"),
                    "end": gap_end.strftime("%Y-%m-%d %H:%M:%S"),
                    "duration_seconds": int(duration),
                    "missing_measurements": int(duration // interval),
                })

    errors = []
    good_indices = []
    for idx, row in df.iterrows():
        reason = _row_reason(row)
        if reason is None:
            good_indices.append(idx)
        else:
            errors.append({"row": int(idx) + 2, "reason": reason})

    for idx in list(good_indices):
        if pd.isna(ts_all.loc[idx]):
            good_indices.remove(idx)
            errors.append({"row": int(idx) + 2, "reason": "timestamp: нечисловое или пустое"})

    df_good = df.loc[good_indices].copy()
    df_good["timestamp"] = ts_all.loc[good_indices].values
    df_good = df_good.sort_values("timestamp").reset_index(drop=False).rename(columns={"index": "_orig_idx"})

    dup_mask = df_good.duplicated(subset=["timestamp"], keep="first")
    duplicates = []
    for pos in df_good[dup_mask].index:
        orig = int(df_good.loc[pos, "_orig_idx"])
        duplicates.append({
            "row": orig + 2,
            "reason": f"дубликат timestamp {df_good.loc[pos, 'timestamp']}",
        })
    df_good = df_good[~dup_mask].drop(columns=["_orig_idx"]).reset_index(drop=True)

    missing_after_cleaning = []
    if len(df_good) >= 2:
        diffs = df_good["timestamp"].diff()
        for i in range(1, len(df_good)):
            if diffs.iloc[i] > interval_td * 1.5:
                gap_start = df_good.loc[i - 1, "timestamp"] + interval_td
                gap_end = df_good.loc[i, "timestamp"]
                duration = (gap_end - gap_start).total_seconds()
                missing_after_cleaning.append({
                    "start": gap_start.strftime("%Y-%m-%d %H:%M:%S"),
                    "end": gap_end.strftime("%Y-%m-%d %H:%M:%S"),
                    "duration_seconds": int(duration),
                    "missing_measurements": int(duration // interval),
                })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_good.to_csv(output_path, index=False, float_format="%.3f")

    report = {
        "source": str(input_path),
        "output": str(output_path),
        "interval_seconds": int(interval),
        "total_rows": total_rows,
        "accepted_rows": int(len(df_good)),
        "excluded_errors": len(errors),
        "excluded_duplicates": len(duplicates),
        "errors": errors,
        "duplicates": duplicates,
        "missing_raw": missing_raw,
        "missing_after_cleaning": missing_after_cleaning,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="Входной CSV")
    parser.add_argument("output", help="Выходной CSV")
    parser.add_argument("--interval", type=int, default=1, help="Ожидаемый интервал, сек")
    parser.add_argument("--report", default=None, help="Путь к JSON-отчёту")
    args = parser.parse_args()
    out = Path(args.output)
    report = Path(args.report) if args.report else out.with_suffix(".report.json")
    code = validate_journal(Path(args.input), out, args.interval, report)
    sys.exit(code)


if __name__ == "__main__":
    main()
