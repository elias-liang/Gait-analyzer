"""Cross-sensor alignment, header consistency, and event-bound checks.

Note: this script reads raw first/last PacketCounter values directly and does
not unwrap the XSens 16-bit counter.  For wrap-aware alignment statistics use
``scripts/smoke_test_align_all.py`` instead.

Checks, for every trial:
  - do all four raw files share the same PacketCounter start/end?
  - do all raw file headers match the expected 10 columns?
  - do all processed headers match the expected 37 columns?
  - are meta gait-event / U-turn sample indices inside the processed row range?
  - are there trials with empty event lists?

Usage:
    python -I scripts/check_alignment_bounds.py data/raw/dataset
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

GROUPS = ("healthy", "ortho", "neuro")
SENSORS = ("HE", "LB", "LF", "RF")
RAW_COLUMNS = ["PacketCounter", "Acc_X", "Acc_Y", "Acc_Z",
               "Gyr_X", "Gyr_Y", "Gyr_Z", "Mag_X", "Mag_Y", "Mag_Z"]
PROCESSED_COLUMNS = ["PacketCounter"] + [
    f"{s}_{sig}_{ax}" for s in SENSORS for sig in ("Acc", "FreeAcc", "Gyr") for ax in ("X", "Y", "Z")
]


def first_line(path: Path) -> list[str]:
    with open(path, "rb") as f:
        raw = f.readline()
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    return raw.rstrip(b"\r\n").decode("utf-8", errors="replace").split("\t")


def tail_lines(path: Path, n: int = 30) -> list[str]:
    with open(path, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        block = min(size, 16384)
        f.seek(size - block)
        data = f.read()
    lines = data.split(b"\n")
    out = []
    for raw in lines[-n:]:
        if raw.startswith(b"\xef\xbb\xbf"):
            raw = raw[3:]
        out.append(raw.rstrip(b"\r").decode("utf-8", errors="replace"))
    return out


def first_pc(path: Path) -> float | None:
    with open(path, encoding="utf-8-sig") as f:
        f.readline()
        line = f.readline()
    fields = line.rstrip("\r\n").split("\t")
    try:
        return float(fields[0])
    except (IndexError, ValueError):
        return None


def last_pc(path: Path) -> float | None:
    for line in reversed(tail_lines(path)):
        fields = line.split("\t")
        if fields and fields[0] != "":
            try:
                return float(fields[0])
            except ValueError:
                continue
    return None


def count_rows(path: Path) -> int:
    with open(path, "rb") as f:
        return sum(1 for _ in f) - 1  # minus header


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/dataset").resolve()
    data_root = root / "data"

    raw_header_variants = Counter()
    proc_header_variants = Counter()
    start_diffs = Counter()
    end_diffs = Counter()
    trials = 0
    event_oob = []
    uturn_oob = []
    empty_events = []
    missing_raw = []
    max_event_margin = []

    for group in GROUPS:
        for cohort_dir in sorted(p for p in (data_root / group).iterdir() if p.is_dir()):
            for subject_dir in sorted(p for p in cohort_dir.iterdir() if p.is_dir()):
                for trial_dir in sorted(p for p in subject_dir.iterdir() if p.is_dir()):
                    trials += 1
                    trial_id = trial_dir.name
                    meta_path = trial_dir / f"{trial_id}_meta.json"
                    meta = json.load(open(meta_path, encoding="utf-8-sig"))

                    starts = {}
                    ends = {}
                    for s in SENSORS:
                        p = trial_dir / f"{trial_id}_raw_data_{s}.txt"
                        if not p.exists():
                            missing_raw.append((trial_id, s))
                            continue
                        h = first_line(p)
                        raw_header_variants[tuple(h)] += 1
                        starts[s] = first_pc(p)
                        ends[s] = last_pc(p)

                    # start alignment
                    if len(starts) == 4:
                        vals = list(starts.values())
                        if len(set(vals)) != 1:
                            start_diffs[tuple(sorted(starts.items()))] += 1
                    if len(ends) == 4:
                        vals = list(ends.values())
                        # ends can differ by a few samples because of packet loss
                        if max(vals) - min(vals) > 10:
                            end_diffs[tuple(sorted(ends.items()))] += 1

                    # processed header + row count
                    proc = next(iter(trial_dir.glob("*processed*.txt")), None)
                    if proc is None:
                        continue
                    proc_header_variants[tuple(first_line(proc))] += 1
                    n_rows = count_rows(proc)

                    # event bounds
                    for side in ("leftGaitEvents", "rightGaitEvents"):
                        events = meta.get(side) or []
                        if not events:
                            empty_events.append((trial_id, side))
                        for pair in events:
                            if pair and len(pair) == 2:
                                if pair[0] < 0 or pair[1] > n_rows - 1:
                                    event_oob.append((trial_id, side, pair, n_rows))
                    ub = meta.get("uturnBoundaries")
                    if ub and len(ub) == 2:
                        if ub[0] < 0 or ub[1] > n_rows - 1:
                            uturn_oob.append((trial_id, ub, n_rows))
                    # margin: how close is the last event to the end?
                    last_ev = 0
                    for side in ("leftGaitEvents", "rightGaitEvents"):
                        for pair in (meta.get(side) or []):
                            if pair and len(pair) == 2:
                                last_ev = max(last_ev, int(pair[1]))
                    max_event_margin.append((n_rows - 1 - last_ev, trial_id, n_rows, last_ev))

    print("=" * 70)
    print("ALIGNMENT / HEADER / BOUNDS CHECK")
    print("=" * 70)
    print(f"trials checked: {trials}")
    print(f"raw header variants: {len(raw_header_variants)}")
    for h, c in raw_header_variants.most_common(5):
        print(f"  {c:5d}  ncols={len(h)}  {h}")
    print(f"processed header variants: {len(proc_header_variants)}")
    for h, c in proc_header_variants.most_common(5):
        print(f"  {c:5d}  ncols={len(h)}  first={h[:3]} last={h[-3:]}")
    print(f"trials with raw start-counter mismatch: {sum(start_diffs.values())}")
    for k, c in start_diffs.most_common(5):
        print(f"  {c:5d}  {k}")
    print(f"trials with raw end-counter spread > 10 samples: {sum(end_diffs.values())}")
    for k, c in end_diffs.most_common(5):
        print(f"  {c:5d}  {k}")
    print(f"missing raw files: {len(missing_raw)} {missing_raw[:5]}")
    print(f"empty event lists: {len(empty_events)} {empty_events[:10]}")
    print(f"event pairs out of bounds: {len(event_oob)}")
    for row in event_oob[:10]:
        print("  ", row)
    print(f"U-turn boundaries out of bounds: {len(uturn_oob)}")
    for row in uturn_oob[:10]:
        print("  ", row)
    print("smallest margins (processed rows - 1 - last event):")
    for margin, trial_id, n_rows, last_ev in sorted(max_event_margin)[:10]:
        print(f"  {trial_id}: margin={margin} n_rows={n_rows} last_event={last_ev}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
