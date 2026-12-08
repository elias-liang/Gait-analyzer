"""Multi-channel plots for one trial.

Figures are written with a non-interactive backend by default (``Agg``) so
they can be generated in scripts/CI.  Set ``MPLBACKEND`` before importing if
you need an interactive backend.

Examples
--------
::

    from gait.data_loader import load_trial
    from gait.plot import plot_overview, plot_sensor

    trial = load_trial("data/raw/dataset", "HS_1_1")
    plot_overview(trial, output="outputs/figures/HS_1_1_overview.png")
    plot_sensor(trial, "LF", output="outputs/figures/HS_1_1_LF.png")

Command line::

    python -m gait.plot --base data/raw/dataset --trial HS_1_1 \
        --output outputs/figures/HS_1_1_overview.png
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib

if not os.environ.get("MPLBACKEND"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .data_loader import SENSORS, Trial, align_raw_sensors

SENSOR_NAMES = {
    "HE": "Head",
    "LB": "Lower back (L5)",
    "LF": "Left foot",
    "RF": "Right foot",
}

COLORS = {"X": "tab:blue", "Y": "tab:orange", "Z": "tab:green"}


def _time_and_columns(trial: Trial, source: str, sensor: str, signal: str, t_range=None):
    if source == "processed":
        df = trial.processed
        t = df["t_sec"].to_numpy(dtype=float)
        cols = [f"{sensor}_{signal}_{axis}" for axis in "XYZ"]
        data = df[cols].to_numpy(dtype=float)
    elif source == "raw":
        df = trial.raw[sensor]
        t = df["t_sec"].to_numpy(dtype=float)
        cols = [f"{signal}_{axis}" for axis in "XYZ"]
        data = df[cols].to_numpy(dtype=float)
    elif source == "aligned":
        aligned = align_raw_sensors(trial)
        t = aligned["t_sec"].to_numpy(dtype=float)
        cols = [f"{sensor}_{signal}_{axis}" for axis in "XYZ"]
        data = aligned[cols].to_numpy(dtype=float)
    else:
        raise ValueError(source)

    if t_range is not None:
        t0, t1 = t_range
        mask = (t >= t0) & (t <= t1)
        t = t[mask]
        data = data[mask]
    return t, data


def _add_uturn(ax, trial: Trial, source: str) -> None:
    if source != "processed":
        return
    ub = trial.meta.get("uturnBoundaries")
    if not (isinstance(ub, (list, tuple)) and len(ub) == 2):
        return
    t = trial.processed["t_sec"].to_numpy(dtype=float)
    start, end = int(ub[0]), int(ub[1])
    if 0 <= start < end < len(t):
        ax.axvspan(t[start], t[end], color="0.85", alpha=0.6, zorder=0)


def _add_foot_events(ax, trial: Trial, sensor: str, source: str) -> None:
    if source != "processed" or sensor not in ("LF", "RF"):
        return
    key = "leftGaitEvents" if sensor == "LF" else "rightGaitEvents"
    events = trial.meta.get(key) or []
    t = trial.processed["t_sec"].to_numpy(dtype=float)
    for pair in events:
        if not (isinstance(pair, (list, tuple)) and len(pair) == 2):
            continue
        toe_off, heel_strike = int(pair[0]), int(pair[1])
        if 0 <= toe_off < len(t):
            ax.axvline(t[toe_off], color="tab:red", alpha=0.35, lw=0.8, zorder=1)
        if 0 <= heel_strike < len(t):
            ax.axvline(t[heel_strike], color="tab:green", alpha=0.35, lw=0.8, zorder=1)


def _style_axis(ax, ylabel: str, title: str, show_xlabel: bool) -> None:
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, fontsize=10, loc="left")
    ax.grid(alpha=0.25)
    if show_xlabel:
        ax.set_xlabel("Time (s)", fontsize=9)
    ax.tick_params(labelsize=8)


def plot_overview(
    trial: Trial,
    source: str = "processed",
    sensors: tuple[str, ...] = SENSORS,
    t_range: tuple[float, float] | None = None,
    output: str | Path | None = None,
    show: bool = False,
    events: bool = True,
    uturn: bool = True,
    dpi: int = 200,
):
    """Plot Acc and Gyr (X/Y/Z) for each sensor in a 4×2 grid.

    ``source='processed'`` uses the officially homogenised frame and can
    overlay meta gait events (red=toe-off, green=heel-strike) and U-turn
    shading.  ``source='raw'`` uses each sensor's own frame and its own
    per-sensor ``t_sec``; event/U-turn overlays are skipped because raw
    sensors do not share the processed grid.  ``source='aligned'`` uses
    :func:`gait.data_loader.align_raw_sensors` on a common global time axis.
    """
    n = len(sensors)
    fig, axes = plt.subplots(
        n, 2, figsize=(16, max(3.0, 2.1 * n)), sharex=True, squeeze=False
    )
    for row, sensor in enumerate(sensors):
        for col, signal in enumerate(("Acc", "Gyr")):
            ax = axes[row, col]
            t, data = _time_and_columns(trial, source, sensor, signal, t_range=t_range)
            for i, axis in enumerate("XYZ"):
                ax.plot(t, data[:, i], color=COLORS[axis], lw=0.9, label=axis)
            if uturn:
                _add_uturn(ax, trial, source)
            if events and signal == "Gyr":
                _add_foot_events(ax, trial, sensor, source)
            unit = "m/s²" if signal == "Acc" else "rad/s"
            _style_axis(
                ax,
                ylabel=f"{signal} ({unit})",
                title=f"{sensor} — {SENSOR_NAMES.get(sensor, sensor)} — {signal}",
                show_xlabel=row == n - 1,
            )
            ax.legend(loc="upper right", fontsize=7, ncol=3, framealpha=0.8)

    handles = [
        Line2D([0], [0], color="tab:red", lw=1.2, label="toe-off"),
        Line2D([0], [0], color="tab:green", lw=1.2, label="heel-strike"),
        Line2D([0], [0], color="0.6", lw=6, alpha=0.4, label="U-turn"),
    ]
    show_event_legend = source == "processed" and (events or uturn)
    if show_event_legend:
        fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)

    title = f"{trial.trial_id} | {trial.sensor} | {trial.group}/{trial.cohort}"
    fig.suptitle(title, fontsize=12, y=0.995)
    fig.tight_layout(rect=[0, 0.03 if show_event_legend else 0, 1, 0.97])

    if output is not None:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=dpi, bbox_inches="tight")
        print(f"saved: {output}")
    if show:
        plt.show()
    return fig, axes


def plot_sensor(
    trial: Trial,
    sensor: str,
    source: str = "processed",
    t_range: tuple[float, float] | None = None,
    output: str | Path | None = None,
    show: bool = False,
    events: bool = True,
    uturn: bool = True,
    dpi: int = 200,
):
    """Plot one sensor: top Acc, bottom Gyr (each X/Y/Z)."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
    for ax, signal in zip(axes, ("Acc", "Gyr")):
        t, data = _time_and_columns(trial, source, sensor, signal, t_range=t_range)
        for i, axis in enumerate("XYZ"):
            ax.plot(t, data[:, i], color=COLORS[axis], lw=0.9, label=axis)
        if uturn:
            _add_uturn(ax, trial, source)
        if events and signal == "Gyr":
            _add_foot_events(ax, trial, sensor, source)
        unit = "m/s²" if signal == "Acc" else "rad/s"
        _style_axis(
            ax,
            ylabel=f"{signal} ({unit})",
            title=f"{trial.trial_id} — {sensor} — {SENSOR_NAMES.get(sensor, sensor)} — {signal}",
            show_xlabel=signal == "Gyr",
        )
        ax.legend(loc="upper right", fontsize=8, ncol=3, framealpha=0.8)
    fig.tight_layout()
    if output is not None:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=dpi, bbox_inches="tight")
        print(f"saved: {output}")
    if show:
        plt.show()
    return fig, axes


def plot_channels(
    trial: Trial,
    channels: list[str] | list[tuple[str, str]],
    source: str = "processed",
    t_range: tuple[float, float] | None = None,
    output: str | Path | None = None,
    show: bool = False,
    dpi: int = 200,
):
    """Plot arbitrary channels on one axis.

    * ``source='processed'``: ``channels`` are full column names such as
      ``["LF_Acc_X", "LF_Gyr_Y"]``.
    * ``source='raw'``: ``channels`` are ``(sensor, column)`` tuples such as
      ``[("LF", "Gyr_Y"), ("RF", "Gyr_Y")]``.
    """
    fig, ax = plt.subplots(figsize=(14, 4.5))
    if source == "processed":
        df = trial.processed
        t = df["t_sec"].to_numpy(dtype=float)
        for col in channels:
            if isinstance(col, tuple):
                raise ValueError("processed source expects column-name strings")
            ax.plot(t, df[col].to_numpy(dtype=float), lw=0.9, label=col)
    elif source == "raw":
        for item in channels:
            if not (isinstance(item, tuple) and len(item) == 2):
                raise ValueError("raw source expects (sensor, column) tuples")
            sensor, col = item
            df = trial.raw[sensor]
            ax.plot(df["t_sec"].to_numpy(dtype=float), df[col].to_numpy(dtype=float),
                    lw=0.9, label=f"{sensor}_{col}")
    else:
        raise ValueError(source)

    if t_range is not None:
        ax.set_xlim(t_range)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Signal")
    ax.set_title(f"{trial.trial_id} — selected channels")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    fig.tight_layout()
    if output is not None:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=dpi, bbox_inches="tight")
        print(f"saved: {output}")
    if show:
        plt.show()
    return fig, ax


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot one trial.")
    parser.add_argument("--base", default="data/raw/dataset")
    parser.add_argument("--trial", required=True)
    parser.add_argument("--source", choices=("processed", "raw", "aligned"), default="processed")
    parser.add_argument("--sensor", choices=SENSORS, default=None)
    parser.add_argument("--channels", default=None, help="comma-separated processed columns")
    parser.add_argument("--t-start", type=float, default=None)
    parser.add_argument("--t-end", type=float, default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()

    from .data_loader import load_trial

    trial = load_trial(args.base, args.trial)
    t_range = None
    if args.t_start is not None or args.t_end is not None:
        t_range = (args.t_start if args.t_start is not None else 0.0,
                   args.t_end if args.t_end is not None else 1e9)
    if args.channels:
        channels = [c.strip() for c in args.channels.split(",") if c.strip()]
        plot_channels(trial, channels, source=args.source, t_range=t_range,
                      output=args.output, dpi=args.dpi)
    elif args.sensor:
        plot_sensor(trial, args.sensor, source=args.source, t_range=t_range,
                    output=args.output, dpi=args.dpi)
    else:
        plot_overview(trial, source=args.source, t_range=t_range,
                      output=args.output, dpi=args.dpi)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
