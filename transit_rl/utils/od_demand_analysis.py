"""
od_demand_analysis.py
=====================

Standalone analysis of the 24 hourly Origin-Destination (OD) demand matrices and
the Mandl benchmark network used by the transit-route RL framework.

Run from the project root:

    python -m transit_rl.utils.od_demand_analysis

Reads (never modifies):
    transit_rl/data/input/od/od_hour_00.csv ... od_hour_23.csv
    transit_rl/data/input/mandl_links.csv

Writes everything under:
    results/od_analysis/

Design notes
------------
* The CSV layout is *inspected*, not assumed: the script accepts a bare 15x15
  body, or a body with a header row and/or an index column, and reports which
  layout it found for every file.
* Invalid data is never silently repaired.  Problems are collected and written
  to the report.  For the plots only, non-finite cells (NaN / inf) are treated
  as 0 -- this is stated explicitly in the report whenever it happens.
* All 24 heatmaps and the dashboard share ONE global colour scale
  (vmin = 0, vmax = largest OD value found in any hour).
* "Per-hour statistics" (mean / max / active pairs) are computed on the
  off-diagonal OD pairs (15 x 14 = 210); hourly TOTAL demand sums every cell,
  as requested, and the diagonal is reported separately.
* Only depends on: numpy, pandas, matplotlib, networkx.
"""

from __future__ import annotations

import re
import sys
import textwrap
from io import StringIO
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: no display needed
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle
from matplotlib.lines import Line2D

# =============================================================================
# 0. CONFIGURATION
# =============================================================================
N_STOPS = 15
N_HOURS = 24
N_OFFDIAG = N_STOPS * (N_STOPS - 1)  # 210 OD pairs excluding origin == destination

# utils/ -> transit_rl/ -> project_root/
PROJECT_ROOT = Path(__file__).resolve().parents[2]
OD_DIR = PROJECT_ROOT / "transit_rl" / "data" / "input" / "od"
LINKS_CSV = PROJECT_ROOT / "transit_rl" / "data" / "input" / "mandl_links.csv"
OUT_DIR = PROJECT_ROOT / "results" / "od_analysis"
HEATMAP_DIR = OUT_DIR / "hourly_heatmaps"
OD_FILE_PATTERN = "od_hour_{hour:02d}.csv"

TOP_N_PAIRS = 10
CMAP_NAME = "YlOrRd"      # sequential colour map for demand
ZERO_COLOUR = "#d0d0d0"   # zero-demand cells are drawn flat grey
DPI = 150

# Thresholds used ONLY to decide which observations get flagged in the report.
COSINE_SIMILAR = 0.98     # hourly spatial pattern "nearly identical" to daily mean
FLAT_PROFILE_RATIO = 1.5  # peak/trough below this -> nearly flat daily profile
CONCENTRATION_X = 5.0     # top-10 share this many times the uniform share -> flagged

# Column-name candidates when inspecting mandl_links.csv
SRC_NAMES = ["from", "source", "origin", "u", "node1", "start", "from_stop",
             "from_node", "orig", "i", "stop1", "stop_1", "from_id"]
DST_NAMES = ["to", "target", "destination", "v", "node2", "end", "to_stop",
             "to_node", "dest", "j", "stop2", "stop_2", "to_id"]
W_NAMES = ["travel_time", "time", "weight", "cost", "distance", "length", "dist",
           "minutes", "duration", "travel_time_min", "time_min", "t"]

NONE_TOKENS = {"", "nan", "na", "n/a", "null", "none"}

# (rows, cols) of the raw CSV -> (header_rows, index_cols, description)
MATRIX_LAYOUTS = {
    (N_STOPS + 1, N_STOPS + 1): (1, 1, "16x16: header row + index column + 15x15 body"),
    (N_STOPS + 1, N_STOPS): (1, 0, "16x15: header row + 15x15 body"),
    (N_STOPS, N_STOPS + 1): (0, 1, "15x16: index column + 15x15 body"),
    (N_STOPS, N_STOPS): (0, 0, "15x15: bare matrix, no labels"),
}


# =============================================================================
# 1. SMALL UTILITIES
# =============================================================================
class Report:
    """Collects the plain-text report; also echoes to the console."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def add(self, text: str = "") -> None:
        self.lines.append(text)

    def section(self, title: str) -> None:
        self.lines += ["", "=" * 78, title.upper(), "=" * 78]

    def sub(self, title: str) -> None:
        self.lines += ["", title, "-" * len(title)]

    def bullet(self, text: str, indent: int = 2) -> None:
        pad = " " * indent
        self.lines.append(textwrap.fill(text, width=100, initial_indent=pad + "- ",
                                        subsequent_indent=pad + "  "))

    def save(self, path: Path) -> None:
        path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def log(msg: str) -> None:
    print(msg, flush=True)


def fmt_num(v: float) -> str:
    """Compact human-readable number."""
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    if abs(v) >= 10:
        return f"{v:,.1f}"
    return f"{v:,.2f}"


def fmt_cell(v: float, integer_like: bool) -> str:
    """Text for heatmap cell annotations."""
    if integer_like or abs(v) >= 100:
        return f"{v:.0f}"
    if abs(v) >= 10:
        return f"{v:.1f}"
    return f"{v:.2f}"


def gini(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    if x.size == 0 or x.sum() <= 0:
        return float("nan")
    cum = np.cumsum(x)
    return float((x.size + 1 - 2 * cum.sum() / cum[-1]) / x.size)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else float("nan")


def parse_labels(labels) -> list[int] | None:
    """Extract an integer from every label ('3', 'Stop_3', 'S3'); None if impossible."""
    out = []
    for s in labels:
        m = re.search(r"-?\d+", str(s))
        if not m:
            return None
        out.append(int(m.group()))
    return out


def to_numeric_frame(df: pd.DataFrame) -> tuple[np.ndarray, int]:
    """
    Convert a string DataFrame to floats.  Returns (array, n_non_numeric_text_cells).
    Blank / 'nan' cells become NaN but are NOT counted as text; any other
    unparseable text is counted so that it can be reported.
    """
    coerced = df.apply(pd.to_numeric, errors="coerce")
    lowered = df.apply(lambda col: col.astype(str).str.strip().str.lower())
    bad_text = coerced.isna() & ~lowered.isin(NONE_TOKENS)
    return coerced.to_numpy(dtype=float), int(bad_text.to_numpy().sum())


def read_raw_csv(path: Path) -> pd.DataFrame:
    """Read a CSV as strings with no header assumption; sniff the delimiter."""
    try:
        return pd.read_csv(path, header=None, dtype=str, sep=None, engine="python",
                           encoding="utf-8-sig", keep_default_na=False,
                           skip_blank_lines=True)
    except Exception:  # sniffing can fail on odd files -> fall back to comma
        return pd.read_csv(path, header=None, dtype=str, sep=",", encoding="utf-8-sig",
                           keep_default_na=False, skip_blank_lines=True)


# =============================================================================
# 2. LOADING + VALIDATING THE OD MATRICES
# =============================================================================
@dataclass
class ODFile:
    hour: int
    path: Path
    exists: bool = False
    structure: str = ""
    raw_shape: tuple | None = None
    matrix: np.ndarray | None = None  # exactly as parsed (may hold NaN/inf/negatives)
    row_labels: list | None = None
    col_labels: list | None = None
    issues: list = field(default_factory=list)  # validation failures
    notes: list = field(default_factory=list)   # informational findings
    n_text: int = 0
    n_nan: int = 0
    n_inf: int = 0
    n_neg: int = 0
    diag_sum: float = float("nan")
    diag_nonzero: int = 0


def load_od_file(hour: int) -> ODFile:
    """Inspect the structure of one OD CSV and parse it into a 15x15 array."""
    f = ODFile(hour, OD_DIR / OD_FILE_PATTERN.format(hour=hour))
    if not f.path.is_file():
        f.issues.append("file is missing")
        return f
    f.exists = True
    try:
        raw = read_raw_csv(f.path)
    except Exception as exc:  # noqa: BLE001
        f.issues.append(f"could not be read: {exc}")
        return f

    f.raw_shape = raw.shape
    layout = MATRIX_LAYOUTS.get(raw.shape)
    if layout is None:
        f.structure = f"unrecognised shape {raw.shape}"
        f.issues.append(f"unexpected raw CSV shape {raw.shape}; expected one of "
                        f"{sorted(MATRIX_LAYOUTS)} (15x15 body with optional labels)")
        return f

    header_rows, index_cols, desc = layout
    f.structure = desc
    body = raw.iloc[header_rows:, index_cols:]
    if header_rows:
        f.col_labels = list(raw.iloc[0, index_cols:])
    if index_cols:
        f.row_labels = list(raw.iloc[header_rows:, 0])
    f.matrix, f.n_text = to_numeric_frame(body)
    return f


def validate_od_file(f: ODFile) -> None:
    """Check labels, numeric content and the diagonal.  Nothing is modified."""
    if f.matrix is None:
        return
    m = f.matrix

    # --- stop numbering ------------------------------------------------------
    parsed = {}
    for name, labels in (("column", f.col_labels), ("row", f.row_labels)):
        if labels is None:
            continue
        ints = parse_labels(labels)
        parsed[name] = ints
        if ints is None:
            f.notes.append(f"{name} labels are not numeric (e.g. {labels[:3]}); "
                           f"stops are assumed to be 1..15 by position")
        elif ints == list(range(1, N_STOPS + 1)):
            pass
        elif ints == list(range(0, N_STOPS)):
            f.notes.append(f"{name} labels run 0..14 (zero-indexed); position i is read as stop i+1")
        else:
            f.issues.append(f"{name} labels {ints} are not 1..15")
    if "row" in parsed and "column" in parsed and parsed["row"] != parsed["column"]:
        f.issues.append("row labels differ from column labels")

    # --- numeric content -----------------------------------------------------
    f.n_nan = int(np.isnan(m).sum())
    f.n_inf = int(np.isinf(m).sum())
    f.n_neg = int((m < 0).sum())
    if f.n_text:
        f.issues.append(f"{f.n_text} cell(s) contain non-numeric text")
    if f.n_nan:
        f.issues.append(f"{f.n_nan} NaN / blank cell(s)")
    if f.n_inf:
        f.issues.append(f"{f.n_inf} infinite cell(s)")
    if f.n_neg:
        f.issues.append(f"{f.n_neg} negative cell(s)")

    # --- diagonal (origin == destination) -----------------------------------
    diag = np.diag(m)
    finite = np.isfinite(diag)
    f.diag_sum = float(diag[finite].sum())
    f.diag_nonzero = int((finite & (diag != 0)).sum())


def usable_matrix(f: ODFile) -> np.ndarray | None:
    """
    Matrix used for plotting/statistics.  Non-finite cells are set to 0 here
    (and ONLY here); this is reported whenever it applies.  Negative values are
    kept as-is.
    """
    if f.matrix is None:
        return None
    return np.where(np.isfinite(f.matrix), f.matrix, 0.0)


# =============================================================================
# 3. SUMMARY TABLES
# =============================================================================
OFFDIAG_MASK = ~np.eye(N_STOPS, dtype=bool)


def stack_matrices(mats: list) -> np.ndarray:
    """(24, 15, 15) array; hours with no usable matrix are filled with NaN."""
    return np.stack([m if m is not None else np.full((N_STOPS, N_STOPS), np.nan)
                     for m in mats])


def build_hourly_summary(stack: np.ndarray) -> pd.DataFrame:
    totals = np.nansum(stack, axis=(1, 2))
    available = ~np.isnan(stack).all(axis=(1, 2))
    daily_total = totals[available].sum()
    rows = []
    for h in range(N_HOURS):
        if not available[h]:
            rows.append({"hour": h, "label": f"{h:02d}:00", "total_demand": np.nan})
            continue
        m = stack[h]
        off = m[OFFDIAG_MASK]
        active = off > 0
        flat_idx = int(np.argmax(np.where(OFFDIAG_MASK, m, -np.inf)))
        mo, md = divmod(flat_idx, N_STOPS)
        rows.append({
            "hour": h,
            "label": f"{h:02d}:00",
            "total_demand": totals[h],
            "diagonal_demand": float(np.trace(m)),
            "offdiag_demand": float(off.sum()),
            "mean_od_demand": float(off.mean()),
            "mean_active_od_demand": float(off[active].mean()) if active.any() else 0.0,
            "median_active_od_demand": float(np.median(off[active])) if active.any() else 0.0,
            "max_od_demand": float(off.max()),
            "max_od_pair": f"{mo + 1}->{md + 1}" if off.max() > 0 else "",
            "active_od_pairs": int(active.sum()),
            "active_od_pairs_pct": 100.0 * active.sum() / N_OFFDIAG,
            "pct_of_daily_demand": 100.0 * totals[h] / daily_total if daily_total > 0 else np.nan,
        })
    return pd.DataFrame(rows)


def build_pair_summary(stack: np.ndarray) -> pd.DataFrame:
    """One row per off-diagonal OD pair, ranked by total daily demand."""
    totals = np.nansum(stack, axis=(1, 2))
    totals_safe = np.where(totals > 0, totals, np.nan)
    daily = np.nansum(stack, axis=0)
    daily_total = float(daily.sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        hourly_pct = 100.0 * stack / totals_safe[:, None, None]

    rows = []
    for o in range(N_STOPS):
        for d in range(N_STOPS):
            if o == d:
                continue
            series = stack[:, o, d]
            all_nan = np.isnan(series).all()
            peak_val = np.nanmax(series) if not all_nan else np.nan
            rows.append({
                "origin": o + 1,
                "destination": d + 1,
                "daily_demand": float(daily[o, d]),
                "pct_of_daily_demand": 100.0 * daily[o, d] / daily_total if daily_total > 0 else np.nan,
                "mean_hourly_demand": float(np.nanmean(series)) if not all_nan else np.nan,
                "hours_active": int(np.nansum(series > 0)),
                "peak_hour": int(np.nanargmax(series)) if (not all_nan and peak_val > 0) else np.nan,
                "peak_hour_demand": peak_val,
                "max_pct_of_hourly_demand": float(np.nanmax(hourly_pct[:, o, d])) if not all_nan else np.nan,
            })
    df = pd.DataFrame(rows)
    df = df.sort_values(["daily_demand", "origin", "destination"],
                        ascending=[False, True, True]).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    return df


# =============================================================================
# 4. DEMAND PLOTS
# =============================================================================
def make_cmap():
    cmap = plt.get_cmap(CMAP_NAME).copy()
    cmap.set_bad(ZERO_COLOUR)  # masked (zero / missing) cells -> flat grey
    return cmap


def mask_zero(a: np.ndarray) -> np.ma.MaskedArray:
    return np.ma.masked_where(~np.isfinite(a) | (a == 0), a)


def is_integer_like(arrays: list) -> bool:
    vals = np.concatenate([a.ravel() for a in arrays])
    vals = vals[np.isfinite(vals)]
    return bool(vals.size == 0 or np.allclose(vals, np.round(vals)))


def plot_hour_heatmap(m: np.ndarray, hour: int, vmax: float, integer_like: bool,
                      out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 9.5))
    cmap = make_cmap()
    im = ax.imshow(mask_zero(m), cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")

    ticks = np.arange(N_STOPS)
    ax.set_xticks(ticks, labels=ticks + 1)
    ax.set_yticks(ticks, labels=ticks + 1)
    ax.set_xticks(np.arange(-0.5, N_STOPS, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, N_STOPS, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.0)
    ax.tick_params(which="minor", length=0)
    ax.set_xlabel("Destination stop")
    ax.set_ylabel("Origin stop")

    # dotted frame around diagonal cells (origin == destination)
    for k in range(N_STOPS):
        ax.add_patch(Rectangle((k - 0.5, k - 0.5), 1, 1, fill=False, ec="black",
                               lw=0.8, ls=":"))
    # actual demand values inside non-zero cells
    for i in range(N_STOPS):
        for j in range(N_STOPS):
            v = m[i, j]
            if v != 0:
                ax.text(j, i, fmt_cell(v, integer_like), ha="center", va="center",
                        fontsize=7, color="white" if v > 0.6 * vmax else "black")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label(f"Passenger demand (global scale 0 - {fmt_num(vmax)})")

    off = m[OFFDIAG_MASK]
    ax.set_title(f"Hourly OD demand  -  {hour:02d}:00 to {hour:02d}:59\n"
                 f"total = {fmt_num(m.sum())}  |  active OD pairs = {int((off > 0).sum())}/{N_OFFDIAG}",
                 fontsize=13)
    ax.legend(handles=[Patch(fc=ZERO_COLOUR, ec="grey", label="zero demand"),
                       Patch(fc="none", ec="black", ls=":", label="diagonal (origin = destination)")],
              loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def plot_dashboard(mats: list, vmax: float, out_path: Path) -> None:
    fig, axes = plt.subplots(4, 6, figsize=(27, 19))
    cmap = make_cmap()
    norm = Normalize(vmin=0, vmax=vmax)
    tick_pos, tick_lab = [0, 4, 9, 14], [1, 5, 10, 15]
    for h, ax in zip(range(N_HOURS), axes.ravel()):
        m = mats[h]
        if m is None:
            ax.text(0.5, 0.5, "missing / unreadable", ha="center", va="center")
            ax.set_title(f"{h:02d}:00", fontweight="bold")
            ax.set_xticks([]); ax.set_yticks([])
            continue
        ax.imshow(mask_zero(m), cmap=cmap, norm=norm, interpolation="nearest")
        ax.set_title(f"{h:02d}:00  (total {fmt_num(m.sum())})", fontsize=11, fontweight="bold")
        ax.set_xticks(tick_pos, labels=tick_lab)
        ax.set_yticks(tick_pos, labels=tick_lab)
        ax.tick_params(labelsize=8)
        if h % 6 == 0:
            ax.set_ylabel("Origin")
        if h >= 18:
            ax.set_xlabel("Destination")
    fig.suptitle("24-hour OD demand dashboard - one shared colour scale across all hours "
                 "(grey = zero demand)", fontsize=18, y=0.985)
    fig.subplots_adjust(left=0.04, right=0.91, top=0.93, bottom=0.04, wspace=0.28, hspace=0.32)
    cax = fig.add_axes([0.93, 0.15, 0.014, 0.7])
    fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, label="Passenger demand")
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def plot_total_demand(hourly: pd.DataFrame, out_path: Path) -> None:
    x = hourly["hour"].to_numpy()
    y = hourly["total_demand"].to_numpy(dtype=float)
    valid = np.where(np.isfinite(y))[0]
    order = valid[np.argsort(-y[valid])]
    top3, bottom3 = set(order[:3]), set(order[-3:])
    colours = ["#c0392b" if i in top3 else "#2e86c1" if i in bottom3 else "#95a5a6"
               for i in range(N_HOURS)]

    fig, ax = plt.subplots(figsize=(14, 6.5))
    bars = ax.bar(x, np.nan_to_num(y), color=colours, edgecolor="black", linewidth=0.4)
    ax.bar_label(bars, labels=[fmt_num(v) if np.isfinite(v) else "n/a" for v in y],
                 fontsize=8, rotation=90, padding=3)
    if valid.size:
        mean = np.nanmean(y)
        ax.axhline(mean, color="black", ls="--", lw=1, label=f"mean = {fmt_num(mean)}")
    ax.set_xticks(x, labels=[f"{h:02d}" for h in x])
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Total demand (sum of all OD cells)")
    ax.set_title("Total passenger demand per hour")
    ax.set_ylim(0, (np.nanmax(y) if valid.size else 1) * 1.18)
    ax.legend(handles=[Patch(fc="#c0392b", label="3 highest hours"),
                       Patch(fc="#2e86c1", label="3 lowest hours"),
                       Patch(fc="#95a5a6", label="other hours")] + ax.get_legend_handles_labels()[0],
              loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def plot_stop_hour_heatmap(arr: np.ndarray, title: str, cbar_label: str,
                           integer_like: bool, out_path: Path) -> None:
    """arr has shape (15 stops, 24 hours)."""
    finite = arr[np.isfinite(arr)]
    vmax = float(finite.max()) if finite.size and finite.max() > 0 else 1.0
    fig, ax = plt.subplots(figsize=(18, 8.5))
    im = ax.imshow(mask_zero(arr), cmap=make_cmap(), vmin=0, vmax=vmax,
                   aspect="auto", interpolation="nearest")
    ax.set_xticks(np.arange(N_HOURS), labels=[f"{h:02d}" for h in range(N_HOURS)])
    ax.set_yticks(np.arange(N_STOPS), labels=[f"Stop {s}" for s in range(1, N_STOPS + 1)])
    ax.set_xticks(np.arange(-0.5, N_HOURS, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, N_STOPS, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8)
    ax.tick_params(which="minor", length=0)
    for i in range(N_STOPS):
        for j in range(N_HOURS):
            v = arr[i, j]
            if np.isfinite(v) and v != 0:
                ax.text(j, i, fmt_cell(v, integer_like), ha="center", va="center",
                        fontsize=6.5, color="white" if v > 0.6 * vmax else "black")
    ax.set_xlabel("Hour of day")
    ax.set_title(title, fontsize=13)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label=cbar_label)
    ax.legend(handles=[Patch(fc=ZERO_COLOUR, ec="grey", label="zero demand")],
              loc="upper center", bbox_to_anchor=(0.5, -0.08), frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def plot_hourly_distribution(hourly: pd.DataFrame, out_path: Path) -> None:
    x = hourly["hour"].to_numpy()
    xt = [f"{h:02d}" for h in x]
    fig, axs = plt.subplots(2, 2, figsize=(17, 10.5))

    ax = axs[0, 0]
    ax.plot(x, hourly["mean_od_demand"], marker="o", label=f"mean over all {N_OFFDIAG} OD pairs")
    ax.plot(x, hourly["mean_active_od_demand"], marker="s", ls="--",
            label="mean over active pairs only (demand > 0)")
    ax.set_title("Average OD-pair demand"); ax.set_ylabel("Passengers per OD pair"); ax.legend()

    ax = axs[0, 1]
    ax.bar(x, hourly["max_od_demand"], color="#c0392b", edgecolor="black", linewidth=0.4)
    ax.set_title("Maximum OD-pair demand"); ax.set_ylabel("Passengers (largest single OD pair)")
    if hourly["max_od_demand"].notna().any():
        k = int(hourly["max_od_demand"].fillna(-1).idxmax())
        ax.annotate(f"{hourly.loc[k, 'max_od_pair']}\n{fmt_num(hourly.loc[k, 'max_od_demand'])}",
                    (x[k], hourly.loc[k, "max_od_demand"]), ha="center", va="bottom", fontsize=9)
        ax.set_ylim(0, hourly["max_od_demand"].max() * 1.2)

    ax = axs[1, 0]
    ax.bar(x, hourly["active_od_pairs"], color="#2e86c1", edgecolor="black", linewidth=0.4)
    ax.axhline(N_OFFDIAG, color="black", ls="--", lw=1, label=f"all pairs = {N_OFFDIAG}")
    ax.set_title("Number of active OD pairs (demand > 0)"); ax.set_ylabel("Active OD pairs")
    ax.set_ylim(0, N_OFFDIAG * 1.1); ax.legend()

    ax = axs[1, 1]
    ax.bar(x, hourly["pct_of_daily_demand"], color="#27ae60", edgecolor="black", linewidth=0.4)
    ax.axhline(100 / N_HOURS, color="black", ls="--", lw=1, label=f"uniform share = {100 / N_HOURS:.2f}%")
    ax.set_title("Share of daily demand contributed by each hour"); ax.set_ylabel("% of daily demand"); ax.legend()

    for a in axs.ravel():
        a.set_xticks(x, labels=xt, fontsize=8)
        a.set_xlabel("Hour of day")
        a.grid(axis="y", alpha=0.3)
    fig.suptitle("Hourly demand statistics (pair statistics exclude the diagonal)", fontsize=15)
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def plot_concentration(pairs: pd.DataFrame, stack: np.ndarray, out_path: Path) -> None:
    top = pairs.head(TOP_N_PAIRS)
    labels = [f"{int(r.origin)}->{int(r.destination)}" for r in top.itertuples()]
    totals = np.nansum(stack, axis=(1, 2))
    totals_safe = np.where(totals > 0, totals, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        hourly_pct = np.array([100 * stack[:, int(r.origin) - 1, int(r.destination) - 1] / totals_safe
                               for r in top.itertuples()])  # (10, 24)

    fig = plt.figure(figsize=(19, 10.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.45])
    ax_bar, ax_cum, ax_heat = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])

    # (1) volumes of the top pairs
    y = np.arange(len(top))
    ax_bar.barh(y, top["daily_demand"], color="#c0392b", edgecolor="black", linewidth=0.4)
    ax_bar.set_yticks(y, labels=[f"#{i + 1}  {l}" for i, l in enumerate(labels)])
    ax_bar.invert_yaxis()
    for yi, (v, p) in enumerate(zip(top["daily_demand"], top["pct_of_daily_demand"])):
        ax_bar.text(v, yi, f"  {fmt_num(v)} ({p:.1f}%)", va="center", fontsize=9)
    ax_bar.set_xlim(0, top["daily_demand"].max() * 1.35 if len(top) else 1)
    ax_bar.set_xlabel("Daily demand (sum over 24 h)")
    ax_bar.set_title(f"Top {TOP_N_PAIRS} OD pairs - together {top['pct_of_daily_demand'].sum():.1f}% "
                     f"of daily demand")

    # (2) cumulative concentration curve
    srt = np.sort(pairs["daily_demand"].to_numpy())[::-1]
    cum = 100 * np.cumsum(srt) / srt.sum() if srt.sum() > 0 else np.zeros_like(srt)
    ranks = np.arange(1, len(srt) + 1)
    ax_cum.plot(ranks, cum, lw=2, label="observed")
    ax_cum.plot([0, len(srt)], [0, 100], ls="--", color="grey", label="perfectly uniform demand")
    for k in (TOP_N_PAIRS, max(1, int(round(0.1 * len(srt))))):
        ax_cum.scatter([k], [cum[k - 1]], zorder=3, color="#c0392b")
        ax_cum.annotate(f"top {k} pairs: {cum[k - 1]:.1f}%", (k, cum[k - 1]),
                        xytext=(8, -14), textcoords="offset points", fontsize=9)
    ax_cum.set_xlabel("Number of OD pairs (ranked by daily demand)")
    ax_cum.set_ylabel("Cumulative % of daily demand")
    ax_cum.set_title("Cumulative demand concentration"); ax_cum.legend(loc="lower right")
    ax_cum.grid(alpha=0.3)

    # (3) share of each hour's demand carried by the top pairs
    vmax = np.nanmax(hourly_pct) if np.isfinite(hourly_pct).any() else 1.0
    im = ax_heat.imshow(mask_zero(hourly_pct), cmap=make_cmap(), vmin=0, vmax=max(vmax, 1e-9),
                        aspect="auto", interpolation="nearest")
    ax_heat.set_xticks(np.arange(N_HOURS), labels=[f"{h:02d}" for h in range(N_HOURS)])
    ax_heat.set_yticks(y, labels=[f"#{i + 1}  {l}" for i, l in enumerate(labels)])
    for i in range(hourly_pct.shape[0]):
        for j in range(N_HOURS):
            v = hourly_pct[i, j]
            if np.isfinite(v) and v != 0:
                ax_heat.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7,
                             color="white" if v > 0.6 * vmax else "black")
    ax_heat.set_xlabel("Hour of day")
    ax_heat.set_title("Each top pair as % of that hour's total demand (grey = zero)")
    fig.colorbar(im, ax=ax_heat, fraction=0.03, pad=0.02, label="% of hourly demand")
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


# =============================================================================
# 5. NETWORK: LOADING, CONNECTIVITY, PATHS
# =============================================================================
@dataclass
class Network:
    ok: bool = False
    notes: list = field(default_factory=list)
    problems: list = field(default_factory=list)
    G: nx.Graph | None = None        # undirected view (primary for path analysis)
    Gd: nx.DiGraph | None = None     # links exactly as listed in the file
    weight_name: str | None = None
    symmetric: bool = True           # every listed link also appears reversed
    nodes_in_file: set = field(default_factory=set)
    n_rows: int = 0


def _find_col(cols: dict, names: list):
    for n in names:
        if n in cols:
            return cols[n]
    return None


def load_network() -> Network:
    """Inspect mandl_links.csv (edge list or adjacency matrix) and build graphs."""
    net = Network()
    if not LINKS_CSV.is_file():
        net.problems.append(f"links file not found: {LINKS_CSV}")
        return net
    # Read as text so that '#' comment lines (e.g. "# Mandl's Swiss network ...") are skipped.
    try:
        text = LINKS_CSV.read_text(encoding="utf-8-sig")
    except Exception as exc:  # noqa: BLE001
        net.problems.append(f"links file could not be read: {exc}")
        return net
    lines = text.splitlines()
    comments = [l.strip() for l in lines if l.strip().startswith("#")]
    data_lines = [l for l in lines if l.strip() and not l.strip().startswith("#")]
    if comments:
        net.notes.append(f"{len(comments)} comment line(s) skipped: " + " | ".join(comments[:3]))
    if not data_lines:
        net.problems.append("links file has no data lines")
        return net
    try:
        raw = pd.read_csv(StringIO("\n".join(data_lines)), header=None, dtype=str, sep=None,
                          engine="python", skipinitialspace=True, keep_default_na=False)
    except Exception:  # noqa: BLE001
        raw = pd.read_csv(StringIO("\n".join(data_lines)), header=None, dtype=str, sep=",",
                          skipinitialspace=True, keep_default_na=False)
    raw = raw.apply(lambda c: c.astype(str).str.strip())
    net.notes.append(f"links file: {raw.shape[0]} data rows x {raw.shape[1]} columns after removing comments")

    edges: list[tuple[int, int, float]] = []
    layout = MATRIX_LAYOUTS.get(raw.shape)
    if layout is not None:
        hr, ic, desc = layout
        arr, _ = to_numeric_frame(raw.iloc[hr:, ic:])
        net.notes.append(f"read as adjacency / travel-time matrix ({desc}). ASSUMPTION: cells that are "
                         f"finite and > 0 are links (value = weight)")
        net.weight_name = "matrix value"
        for i in range(N_STOPS):
            for j in range(N_STOPS):
                if i != j and np.isfinite(arr[i, j]) and arr[i, j] > 0:
                    edges.append((i + 1, j + 1, float(arr[i, j])))
        net.n_rows = len(edges)
    else:
        # edge list: is the first row a header (any non-numeric cell) or data?
        first_numeric = pd.to_numeric(raw.iloc[0], errors="coerce").notna().all()
        if first_numeric:
            df = raw.copy()
            df.columns = range(raw.shape[1])
            net.notes.append("no header row detected")
        else:
            df = raw.iloc[1:].reset_index(drop=True)
            df.columns = [str(c) for c in raw.iloc[0]]
            net.notes.append(f"header row detected: {list(df.columns)}")
        for c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce") if pd.to_numeric(df[c], errors="coerce").notna().all() else df[c]
        cols = {str(c).strip().lower(): c for c in df.columns}
        src, dst, wcol = _find_col(cols, SRC_NAMES), _find_col(cols, DST_NAMES), _find_col(cols, W_NAMES)
        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        if src is None or dst is None:
            if len(num_cols) < 2:
                net.problems.append("could not identify the structure of the links file")
                return net
            src, dst = num_cols[0], num_cols[1]
            wcol = num_cols[2] if len(num_cols) > 2 else None
            net.notes.append(f"column names not recognised; FALLBACK: columns '{src}' and '{dst}' are the "
                             f"link endpoints" + (f" and '{wcol}' the weight" if wcol is not None
                                                  else "; unit weights (cost = hop count)"))
        else:
            net.notes.append(f"edge list: source='{src}', target='{dst}', weight='{wcol}'")
        u = pd.to_numeric(df[src], errors="coerce")
        v = pd.to_numeric(df[dst], errors="coerce")
        w = pd.to_numeric(df[wcol], errors="coerce") if wcol is not None else pd.Series(1.0, index=df.index)
        net.weight_name = str(wcol) if wcol is not None else None
        bad = u.isna() | v.isna() | w.isna() | ~np.isfinite(w) | (w < 0)
        if bad.any():
            net.problems.append(f"{int(bad.sum())} link row(s) with non-numeric endpoint or missing/invalid/"
                                f"negative weight were excluded: data rows {list(df.index[bad][:10])}")
        keep = ~bad
        u, v, w = u[keep].astype(int), v[keep].astype(int), w[keep].astype(float)
        if len(u) and min(u.min(), v.min()) == 0 and max(u.max(), v.max()) <= N_STOPS - 1:
            net.notes.append("link endpoints are zero-indexed (0..14); shifted by +1 to match stops 1..15")
            u, v = u + 1, v + 1
        edges = list(zip(u, v, w))
        net.n_rows = len(df)

    # ---- build directed graph exactly as listed ----------------------------
    stops = list(range(1, N_STOPS + 1))
    Gd = nx.DiGraph()
    Gd.add_nodes_from(stops)
    n_self = n_dup = n_out = 0
    for a, b, w in edges:
        net.nodes_in_file.update([a, b])
        if a not in stops or b not in stops:
            n_out += 1
            continue
        if a == b:
            n_self += 1
            continue
        if Gd.has_edge(a, b):
            n_dup += 1
            Gd[a][b]["weight"] = min(Gd[a][b]["weight"], w)
        else:
            Gd.add_edge(a, b, weight=w)
    if n_out:
        net.problems.append(f"{n_out} link(s) reference stop ids outside 1..{N_STOPS} and were excluded")
    if n_self:
        net.problems.append(f"{n_self} self-loop link(s) ignored")
    if n_dup:
        net.problems.append(f"{n_dup} duplicate directed link(s); the smaller weight was kept")

    # ---- undirected view ----------------------------------------------------
    G = nx.Graph()
    G.add_nodes_from(stops)
    n_weight_conflict = 0
    for a, b, d in Gd.edges(data=True):
        if G.has_edge(a, b):
            if G[a][b]["weight"] != d["weight"]:
                n_weight_conflict += 1
            G[a][b]["weight"] = min(G[a][b]["weight"], d["weight"])
        else:
            G.add_edge(a, b, weight=d["weight"])
    if n_weight_conflict:
        net.problems.append(f"{n_weight_conflict} link(s) appear in both directions with DIFFERENT weights; "
                            f"the smaller weight is used in the undirected view")

    net.symmetric = all(Gd.has_edge(b, a) for a, b in Gd.edges)
    if not net.symmetric:
        net.notes.append("links are NOT all listed in both directions. Path analysis treats links as "
                         "bidirectional (usual for the Mandl network); the strictly-directed interpretation "
                         "is reported separately.")
    net.G, net.Gd, net.ok = G, Gd, True
    return net


def path_bucket(h) -> str:
    if h is None or not np.isfinite(h):
        return "no path"
    h = int(h)
    return {1: "direct link", 2: "1 intermediate stop", 3: "2 intermediate stops"}.get(h, "3+ intermediate stops")


BUCKET_ORDER = ["direct link", "1 intermediate stop", "2 intermediate stops",
                "3+ intermediate stops", "no path"]


def analyse_network(net: Network, pairs: pd.DataFrame):
    """
    Adds path columns to `pairs` and returns (pairs, stats, edge_load).
    Paths: fewest-hop distance (BFS) decides direct / intermediate classification;
    the cost-weighted shortest path is used for the route shown and for edge loads.
    """
    stats: dict = {}
    G, Gd = net.G, net.Gd
    pairs = pairs.copy()
    stats["missing_stops"] = sorted(set(range(1, N_STOPS + 1)) - net.nodes_in_file)
    stats["isolated"] = [n for n in G.nodes if G.degree(n) == 0]
    comps = sorted((sorted(c) for c in nx.connected_components(G)), key=len, reverse=True)
    stats["components"] = comps
    stats["connected"] = len(comps) == 1
    stats["n_links_undirected"] = G.number_of_edges()
    stats["n_links_directed"] = Gd.number_of_edges()
    stats["degrees"] = dict(G.degree())
    stats["strongly_connected"] = nx.is_strongly_connected(Gd)

    hops = dict(nx.all_pairs_shortest_path_length(G))
    wlen = dict(nx.all_pairs_dijkstra_path_length(G, weight="weight"))
    wpath = dict(nx.all_pairs_dijkstra_path(G, weight="weight"))

    direct, mh, ptype, cost, pstr, phops, dpath = [], [], [], [], [], [], []
    for r in pairs.itertuples():
        o, d = int(r.origin), int(r.destination)
        h = hops[o].get(d, np.nan)
        direct.append(G.has_edge(o, d))
        mh.append(h)
        ptype.append(path_bucket(h))
        cost.append(wlen[o].get(d, np.nan))
        p = wpath[o].get(d)
        pstr.append("-".join(map(str, p)) if p else "")
        phops.append(len(p) - 1 if p else np.nan)
        dpath.append(nx.has_path(Gd, o, d))
    pairs["direct_link"] = direct
    pairs["min_hops"] = mh
    pairs["path_type"] = ptype
    pairs["shortest_path_cost"] = cost
    pairs["shortest_path"] = pstr
    pairs["shortest_path_hops"] = phops
    pairs["directed_path_exists"] = dpath

    reach = pairs["min_hops"].notna()
    stats["reach_pair_hops"] = pairs.loc[reach, "min_hops"]
    stats["diameter_hops"] = int(pairs.loc[reach, "min_hops"].max()) if reach.any() else None
    stats["mean_hops_all_pairs"] = float(pairs.loc[reach, "min_hops"].mean()) if reach.any() else np.nan
    stats["diameter_cost"] = float(pairs["shortest_path_cost"].max()) if reach.any() else np.nan

    # --- demand-related path statistics --------------------------------------
    pos = pairs[pairs["daily_demand"] > 0]
    stats["n_demand_pairs"] = len(pos)
    unreach = pos[~pos["min_hops"].notna()]
    stats["n_unreachable_pairs"] = len(unreach)
    tot_demand = pos["daily_demand"].sum()
    stats["unreachable_demand_share"] = 100 * unreach["daily_demand"].sum() / tot_demand if tot_demand > 0 else np.nan
    undirected_ok = pos["min_hops"].notna()
    stats["n_directed_unreachable"] = int((~pos["directed_path_exists"]).sum())
    stats["directed_unreachable_share"] = (100 * pos.loc[~pos["directed_path_exists"], "daily_demand"].sum()
                                           / tot_demand if tot_demand > 0 else np.nan)

    bucket_tbl = []
    for b in BUCKET_ORDER:
        sel = pos[pos["path_type"] == b]
        bucket_tbl.append((b, len(sel), 100 * len(sel) / len(pos) if len(pos) else np.nan,
                           sel["daily_demand"].sum(),
                           100 * sel["daily_demand"].sum() / tot_demand if tot_demand > 0 else np.nan))
    stats["bucket_table"] = bucket_tbl
    ok_pos = pos[undirected_ok]
    stats["demand_weighted_hops"] = (float(np.average(ok_pos["min_hops"], weights=ok_pos["daily_demand"]))
                                     if len(ok_pos) and ok_pos["daily_demand"].sum() > 0 else np.nan)
    stats["mean_hops_demand_pairs"] = float(ok_pos["min_hops"].mean()) if len(ok_pos) else np.nan
    top = pairs.head(TOP_N_PAIRS)
    stats["mean_hops_top"] = float(top["min_hops"].mean()) if top["min_hops"].notna().any() else np.nan
    # rank correlation (Spearman computed via ranks -> no scipy needed)
    if len(ok_pos) > 2 and ok_pos["min_hops"].nunique() > 1 and ok_pos["daily_demand"].nunique() > 1:
        stats["rank_corr_demand_hops"] = float(ok_pos["daily_demand"].rank().corr(ok_pos["min_hops"].rank()))
    else:
        stats["rank_corr_demand_hops"] = np.nan

    # --- all-or-nothing assignment of daily demand to the weighted shortest path
    load: dict = {tuple(sorted(e)): 0.0 for e in G.edges}
    for r in pos.itertuples():
        p = wpath[int(r.origin)].get(int(r.destination))
        if p:
            for a, b in zip(p[:-1], p[1:]):
                load[tuple(sorted((a, b)))] += r.daily_demand
    stats["edge_load"] = load
    return pairs, stats, load


# =============================================================================
# 6. NETWORK PLOT
# =============================================================================
BUCKET_COLOUR = {"direct link": "#2ca02c", "1 intermediate stop": "#ff7f0e",
                 "2 intermediate stops": "#d62728", "3+ intermediate stops": "#8e0f0f",
                 "no path": "black"}


def plot_network(net: Network, pairs: pd.DataFrame | None, stats: dict | None,
                 stack: np.ndarray, out_path: Path) -> None:
    if not net.ok or pairs is None:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.text(0.5, 0.5, "Network could not be built from mandl_links.csv\n(see report)",
                ha="center", va="center", fontsize=13)
        ax.axis("off")
        fig.savefig(out_path, dpi=DPI)
        plt.close(fig)
        return

    G = net.G
    pos = nx.spring_layout(G, seed=42, iterations=300)  # schematic layout, NOT geographic
    daily = np.nansum(stack, axis=0)
    node_demand = daily.sum(axis=1) + daily.sum(axis=0)  # originating + destined
    nd_norm = node_demand / node_demand.max() if node_demand.max() > 0 else np.zeros_like(node_demand)
    node_sizes = [350 + 1500 * nd_norm[n - 1] for n in G.nodes]
    node_colours = ["#e74c3c" if G.degree(n) == 0 else "#aed6f1" for n in G.nodes]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(22, 10))

    # ---- left: network coloured by assigned demand load ---------------------
    load = stats["edge_load"]
    loads = np.array([load[tuple(sorted(e))] for e in G.edges])
    lmax = loads.max() if loads.size and loads.max() > 0 else 1.0
    cmap, norm = plt.get_cmap("plasma"), Normalize(0, lmax)
    nx.draw_networkx_edges(G, pos, ax=ax1, edge_color=[cmap(norm(v)) for v in loads],
                           width=1.5 + 8 * loads / lmax)
    nx.draw_networkx_nodes(G, pos, ax=ax1, node_size=node_sizes, node_color=node_colours,
                           edgecolors="black")
    nx.draw_networkx_labels(G, pos, ax=ax1, font_size=10, font_weight="bold")
    if net.weight_name:
        nx.draw_networkx_edge_labels(G, pos, ax=ax1, font_size=7,
                                     edge_labels={(a, b): f"{d['weight']:g}" for a, b, d in G.edges(data=True)})
    fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax1, fraction=0.04, pad=0.01,
                 label="Daily demand routed over link (all-or-nothing on cost-shortest paths)")
    ax1.set_title("Mandl network: link load if every OD pair used its cheapest path\n"
                  "node size = originating + destined daily demand; red node = isolated; "
                  "edge labels = link weight", fontsize=11)
    ax1.axis("off")

    # ---- right: top OD pairs as desire lines --------------------------------
    nx.draw_networkx_edges(G, pos, ax=ax2, edge_color="#bbbbbb", width=1.5)
    nx.draw_networkx_nodes(G, pos, ax=ax2, node_size=420, node_color=node_colours, edgecolors="black")
    nx.draw_networkx_labels(G, pos, ax=ax2, font_size=10, font_weight="bold")
    top = pairs.head(TOP_N_PAIRS)
    wmax = top["daily_demand"].max() if len(top) and top["daily_demand"].max() > 0 else 1.0
    for r in top.itertuples():
        o, d = int(r.origin), int(r.destination)
        ax2.add_patch(FancyArrowPatch(
            pos[o], pos[d], connectionstyle="arc3,rad=0.22", arrowstyle="-|>", mutation_scale=18,
            lw=1.5 + 6 * r.daily_demand / wmax, color=BUCKET_COLOUR[r.path_type], alpha=0.8,
            shrinkA=14, shrinkB=14, ls="--" if r.path_type == "no path" else "-"))
    listing = "\n".join(f"#{r.rank:<2d} {int(r.origin):>2d}->{int(r.destination):<2d} "
                        f"{fmt_num(r.daily_demand):>8s}  {r.path_type}" for r in top.itertuples())
    ax2.text(0.01, 0.01, listing, transform=ax2.transAxes, fontsize=8, family="monospace", va="bottom",
             bbox=dict(fc="white", ec="grey", alpha=0.9))
    ax2.legend(handles=[Line2D([0], [0], color=c, lw=3, label=b) for b, c in BUCKET_COLOUR.items()
                        if b in set(top["path_type"])], title="path needed by pair", loc="upper right")
    ax2.set_title(f"Top {TOP_N_PAIRS} OD pairs by daily demand (arrow width = demand)\n"
                  f"grey = physical links; arrow colour = direct vs. via intermediate stops", fontsize=11)
    ax2.axis("off")
    ax1.margins(0.1); ax2.margins(0.1)
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


# =============================================================================
# 7. DEMAND-PATTERN METRICS (used by the report)
# =============================================================================
def compute_demand_metrics(files: list, stack: np.ndarray, hourly: pd.DataFrame,
                           pairs: pd.DataFrame) -> dict:
    M: dict = {}
    tot = hourly["total_demand"].to_numpy(dtype=float)
    avail = np.isfinite(tot)
    M["hours_available"] = int(avail.sum())
    M["daily_total"] = float(np.nansum(tot))
    if not avail.any():
        return M
    idx = np.where(avail)[0]
    M["peak_hour"] = int(idx[np.argmax(tot[idx])])
    M["peak_total"] = float(tot[M["peak_hour"]])
    M["trough_hour"] = int(idx[np.argmin(tot[idx])])
    M["trough_total"] = float(tot[M["trough_hour"]])
    M["ratio"] = M["peak_total"] / M["trough_total"] if M["trough_total"] > 0 else float("inf")
    M["zero_hours"] = [int(h) for h in idx if tot[h] == 0]
    M["mean_total"] = float(np.nanmean(tot))
    M["top3_hours"] = [int(h) for h in idx[np.argsort(-tot[idx])][:3]]
    M["top3_share"] = float(100 * tot[M["top3_hours"]].sum() / M["daily_total"]) if M["daily_total"] > 0 else np.nan
    # local maxima on the circular 24h profile (only counted when >= the daily mean)
    peaks = [h for h in range(N_HOURS) if avail[h] and avail[(h - 1) % N_HOURS] and avail[(h + 1) % N_HOURS]
             and tot[h] > tot[(h - 1) % N_HOURS] and tot[h] >= tot[(h + 1) % N_HOURS] and tot[h] >= M["mean_total"]]
    M["local_peaks"] = peaks

    act = hourly["active_od_pairs"].to_numpy(dtype=float)
    M["active_min"], M["active_mean"], M["active_max"] = np.nanmin(act), np.nanmean(act), np.nanmax(act)
    M["pairs_ever_active"] = int((pairs["daily_demand"] > 0).sum())

    vals = np.concatenate([stack[h][OFFDIAG_MASK] for h in idx])
    nz = vals[vals > 0]
    M["zero_fraction"] = float(100 * (vals == 0).mean())
    if nz.size:
        M["nz_min"], M["nz_median"], M["nz_mean"], M["nz_max"] = nz.min(), float(np.median(nz)), nz.mean(), nz.max()
    M["integer_like"] = is_integer_like([stack[h] for h in idx])

    # concentration
    d = pairs["daily_demand"].to_numpy()
    total_pairs = d.sum()
    M["top10_share"] = float(100 * d[:TOP_N_PAIRS].sum() / total_pairs) if total_pairs > 0 else np.nan
    M["uniform_top10_share"] = 100 * TOP_N_PAIRS / N_OFFDIAG
    k10 = int(round(0.1 * len(d)))
    M["top10pct_share"] = float(100 * d[:k10].sum() / total_pairs) if total_pairs > 0 else np.nan
    M["top10pct_k"] = k10
    M["gini_pairs"] = gini(d)

    # stop-level concentration
    daily = np.nansum(stack, axis=0)
    out_tot, in_tot = daily.sum(axis=1), daily.sum(axis=0)
    M["out_tot"], M["in_tot"] = out_tot, in_tot
    M["no_origin_stops"] = [i + 1 for i in range(N_STOPS) if out_tot[i] == 0]
    M["no_dest_stops"] = [i + 1 for i in range(N_STOPS) if in_tot[i] == 0]
    if out_tot.sum() > 0:
        M["top3_origins"] = [(int(i) + 1, float(100 * out_tot[i] / out_tot.sum())) for i in np.argsort(-out_tot)[:3]]
        M["top3_dests"] = [(int(i) + 1, float(100 * in_tot[i] / in_tot.sum())) for i in np.argsort(-in_tot)[:3]]

    # symmetry of flows (correlation of D with D^T over off-diagonal cells)
    def sym_corr(m):
        a = m[OFFDIAG_MASK]
        b = m.T[OFFDIAG_MASK]
        return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else np.nan
    M["sym_daily"] = sym_corr(daily)
    sc = [sym_corr(stack[h]) for h in idx if tot[h] > 0]
    M["sym_hour_min"], M["sym_hour_max"] = (np.nanmin(sc), np.nanmax(sc)) if sc and np.isfinite(sc).any() else (np.nan, np.nan)

    # similarity of every hourly spatial pattern to the daily-mean pattern
    base = daily[OFFDIAG_MASK]
    cos = {int(h): cosine(stack[h][OFFDIAG_MASK], base) for h in idx if tot[h] > 0}
    M["cosine"] = cos
    if cos and np.isfinite(list(cos.values())).any():
        cv = np.array(list(cos.values()), dtype=float)
        M["cos_min"], M["cos_mean"] = float(np.nanmin(cv)), float(np.nanmean(cv))
    # largest change in any cell's share of the hour vs its share of the day (percentage points)
    base_share = 100 * base / base.sum() if base.sum() > 0 else None
    if base_share is not None:
        devs = [np.abs(100 * stack[h][OFFDIAG_MASK] / stack[h][OFFDIAG_MASK].sum() - base_share).max()
                for h in idx if stack[h][OFFDIAG_MASK].sum() > 0]
        M["max_share_dev_pp"] = float(max(devs)) if devs else np.nan

    # identical hourly matrices
    identical = []
    for a in idx:
        for b in idx:
            if a < b and np.array_equal(stack[a], stack[b]) and tot[a] > 0:
                identical.append((int(a), int(b)))
    M["identical_hours"] = identical

    M["diag_hours"] = [(f.hour, f.diag_sum, f.diag_nonzero) for f in files if f.matrix is not None and f.diag_nonzero]
    return M


# =============================================================================
# 8. REPORT
# =============================================================================
def write_report(files: list, cross_issues: list, vmax: float, hourly: pd.DataFrame,
                 pairs: pd.DataFrame, M: dict, net: Network, nstats: dict | None,
                 out_path: Path) -> None:
    rep = Report()
    rep.add("OD DEMAND & MANDL NETWORK ANALYSIS REPORT")
    rep.add(f"Generated : {datetime.now():%Y-%m-%d %H:%M:%S}")
    rep.add(f"Project   : {PROJECT_ROOT}")
    rep.add(f"OD input  : {OD_DIR}")
    rep.add(f"Links     : {LINKS_CSV}")
    rep.add("Input files are only read, never modified.")

    # ---------------------------------------------------------------- 1
    rep.section("1. CSV structure inspection")
    structures: dict = {}
    for f in files:
        structures.setdefault(f.structure or "NOT LOADED", []).append(f.hour)
    for s, hrs in structures.items():
        rep.bullet(f"{s}: hours {', '.join(f'{h:02d}' for h in hrs)}")
    rep.add("")
    rep.add("Stops are numbered 1..15 by position (row i / column j = stop i+1 / j+1), after "
            "checking any labels present in the files.")

    # ---------------------------------------------------------------- 2
    rep.section("2. Data validation")
    n_ok = sum(1 for f in files if f.exists)
    rep.add(f"Files present: {n_ok}/{N_HOURS}")
    n_dim = sum(1 for f in files if f.matrix is not None)
    rep.add(f"Parsed with expected 15x15 dimensions: {n_dim}/{N_HOURS}")
    problems = [(f.hour, f.issues) for f in files if f.issues]
    if not problems and not cross_issues:
        rep.add("No validation problems: all matrices are numeric, finite, non-negative and consistently numbered.")
    for h, iss in problems:
        for i in iss:
            rep.bullet(f"hour {h:02d}: {i}")
    for i in cross_issues:
        rep.bullet(i)
    notes = [(f.hour, n) for f in files for n in f.notes]
    if notes:
        rep.sub("Notes")
        for h, n in notes:
            rep.bullet(f"hour {h:02d}: {n}")
    if any((f.n_nan or f.n_inf) for f in files):
        rep.add("")
        rep.add("NOTE: cells that are NaN/blank/inf were NOT corrected in the files; they are treated as 0 "
                "ONLY inside this analysis' plots/statistics. Fix the source data.")
    if any(f.n_neg for f in files):
        rep.add("NOTE: negative values were left unchanged in the statistics and may distort totals.")

    rep.sub("Diagonal (origin == destination) inspection")
    rep.add(f"{'hour':>4} {'diag sum':>12} {'non-zero diag cells':>20} {'total demand':>14} {'diag % of total':>16}")
    for f in files:
        if f.matrix is None:
            rep.add(f"{f.hour:>4}   (not loaded)")
            continue
        total = np.nansum(usable_matrix(f))
        pct = 100 * f.diag_sum / total if total else float("nan")
        rep.add(f"{f.hour:>4} {fmt_num(f.diag_sum):>12} {f.diag_nonzero:>20} {fmt_num(total):>14} {pct:>15.2f}%")
    if M.get("diag_hours"):
        rep.add("Non-zero diagonal values exist (intra-stop demand cannot be served by any route).")
    else:
        rep.add("All diagonal values are zero.")

    # ---------------------------------------------------------------- 3
    rep.section("3. Demand analysis")
    rep.add(f"Global colour scale used for all hourly heatmaps: 0 .. {fmt_num(vmax)}")
    rep.add(f"Hours analysed: {M.get('hours_available', 0)}/{N_HOURS}")
    if M.get("hours_available", 0):
        rep.sub("3.1 Temporal profile")
        rep.bullet(f"Total daily demand (all cells): {fmt_num(M['daily_total'])}")
        rep.bullet(f"Peak hour {M['peak_hour']:02d}:00 = {fmt_num(M['peak_total'])} "
                   f"({100 * M['peak_total'] / M['daily_total']:.1f}% of the day)" if M["daily_total"] > 0
                   else f"Peak hour {M['peak_hour']:02d}:00")
        rep.bullet(f"Lowest hour {M['trough_hour']:02d}:00 = {fmt_num(M['trough_total'])}; "
                   f"peak / lowest ratio = {M['ratio']:.2f}" if np.isfinite(M["ratio"])
                   else f"Lowest hour {M['trough_hour']:02d}:00 = 0 (ratio undefined)")
        rep.bullet(f"Three highest hours: {', '.join(f'{h:02d}:00' for h in M['top3_hours'])} "
                   f"= {M['top3_share']:.1f}% of daily demand (uniform would be {300 / N_HOURS:.1f}%)")
        rep.bullet(f"Local peaks at or above the mean: {', '.join(f'{h:02d}:00' for h in M['local_peaks']) or 'none'}")
        if M["zero_hours"]:
            rep.bullet(f"Hours with zero total demand: {', '.join(f'{h:02d}:00' for h in M['zero_hours'])}")

        rep.sub("3.2 Sparsity and value distribution")
        rep.bullet(f"Active off-diagonal OD pairs per hour: min {M['active_min']:.0f}, mean {M['active_mean']:.1f}, "
                   f"max {M['active_max']:.0f} of {N_OFFDIAG}")
        rep.bullet(f"Pairs with demand in at least one hour: {M['pairs_ever_active']}/{N_OFFDIAG}")
        rep.bullet(f"Zero cells over all analysed hours (off-diagonal): {M['zero_fraction']:.1f}%")
        if "nz_max" in M:
            rep.bullet(f"Non-zero values: min {fmt_num(M['nz_min'])}, median {fmt_num(M['nz_median'])}, "
                       f"mean {fmt_num(M['nz_mean'])}, max {fmt_num(M['nz_max'])}; "
                       f"values are {'integer-valued' if M['integer_like'] else 'NOT all integers (fractional passengers)'}")

        rep.sub("3.3 OD-pair concentration")
        rep.bullet(f"Top {TOP_N_PAIRS} pairs = {M['top10_share']:.1f}% of daily demand "
                   f"(uniform demand would give {M['uniform_top10_share']:.1f}%)")
        rep.bullet(f"Top 10% of pairs ({M['top10pct_k']}) = {M['top10pct_share']:.1f}% of daily demand; "
                   f"Gini coefficient across pairs = {M['gini_pairs']:.3f}")
        rep.add("")
        rep.add(f"  {'rank':>4} {'OD':>7} {'daily':>10} {'% day':>7} {'peak hr':>8} {'peak val':>9} "
                f"{'max % of an hour':>17} {'hrs active':>10}")
        for r in pairs.head(TOP_N_PAIRS).itertuples():
            ph = f"{int(r.peak_hour):02d}:00" if np.isfinite(r.peak_hour) else "n/a"
            rep.add(f"  {r.rank:>4} {f'{int(r.origin)}->{int(r.destination)}':>7} {fmt_num(r.daily_demand):>10} "
                    f"{r.pct_of_daily_demand:>6.2f}% {ph:>8} {fmt_num(r.peak_hour_demand):>9} "
                    f"{r.max_pct_of_hourly_demand:>16.2f}% {r.hours_active:>10}")

        rep.sub("3.4 Stop-level concentration")
        if "top3_origins" in M:
            rep.bullet("Largest origins (share of daily originating demand): "
                       + ", ".join(f"stop {s} ({p:.1f}%)" for s, p in M["top3_origins"]))
            rep.bullet("Largest destinations (share of daily arriving demand): "
                       + ", ".join(f"stop {s} ({p:.1f}%)" for s, p in M["top3_dests"]))
            rep.bullet(f"Stops that never originate demand: {M['no_origin_stops'] or 'none'}; "
                       f"never receive demand: {M['no_dest_stops'] or 'none'}")

        rep.sub("3.5 Structure of the hourly matrices")
        rep.bullet(f"Symmetry (corr. of matrix with its transpose, off-diagonal): daily {M['sym_daily']:.3f}; "
                   f"per hour {M['sym_hour_min']:.3f} .. {M['sym_hour_max']:.3f}")
        if "cos_min" in M:
            rep.bullet(f"Cosine similarity of each hour's OD pattern to the daily-mean pattern: "
                       f"min {M['cos_min']:.4f}, mean {M['cos_mean']:.4f} (1.0 = identical spatial pattern)")
        if "max_share_dev_pp" in M:
            rep.bullet(f"Largest shift of any single OD cell's share between an hour and the whole day: "
                       f"{M['max_share_dev_pp']:.4f} percentage points")
        if M["identical_hours"]:
            rep.bullet("Identical matrices found for hour pairs: "
                       + ", ".join(f"{a:02d}&{b:02d}" for a, b in M["identical_hours"]))

    # ---------------------------------------------------------------- 4
    rep.section("4. Network connectivity (mandl_links.csv)")
    for n in net.notes:
        rep.bullet(n)
    for p in net.problems:
        rep.bullet(f"PROBLEM: {p}")
    if net.ok and nstats is not None:
        s = nstats
        rep.sub("4.1 Structure")
        rep.bullet(f"Stops appearing in the links file: {len(net.nodes_in_file)}/{N_STOPS}; "
                   f"missing: {s['missing_stops'] or 'none'}")
        rep.bullet(f"Unique undirected links: {s['n_links_undirected']}; directed links as listed: "
                   f"{s['n_links_directed']}; every link listed in both directions: {net.symmetric} "
                   f"(the standard Mandl benchmark has 15 nodes and 21 links)")
        rep.bullet(f"Isolated stops (degree 0): {s['isolated'] or 'none'}")
        rep.bullet(f"Connected (treating links as bidirectional): {s['connected']}; components: "
                   + "; ".join(str(c) for c in s["components"]))
        if not net.symmetric:
            rep.bullet(f"Strongly connected if links are strictly directed: {s['strongly_connected']}")
        deg = s["degrees"]
        rep.bullet("Degrees: " + ", ".join(f"{k}:{v}" for k, v in sorted(deg.items())))
        if s["diameter_hops"] is not None:
            rep.bullet(f"Network diameter: {s['diameter_hops']} hops; mean shortest path over all 210 pairs = "
                       f"{s['mean_hops_all_pairs']:.2f} hops; largest cheapest-path cost = {fmt_num(s['diameter_cost'])}")

        rep.sub("4.2 Do positive-demand OD pairs have a path?")
        rep.bullet(f"OD pairs with positive daily demand: {s['n_demand_pairs']}; without any path "
                   f"(undirected): {s['n_unreachable_pairs']} ({s['unreachable_demand_share']:.2f}% of daily demand)")
        if not net.symmetric:
            rep.bullet(f"Without a path under strictly directed links: {s['n_directed_unreachable']} pairs "
                       f"({s['directed_unreachable_share']:.2f}% of demand)")

        rep.sub("4.3 Direct links vs. paths through intermediate stops (demand pairs, fewest hops)")
        rep.add(f"  {'path type':<24}{'pairs':>7}{'% pairs':>9}{'daily demand':>14}{'% demand':>10}")
        for b, n, pp, dd, dp in s["bucket_table"]:
            rep.add(f"  {b:<24}{n:>7}{pp:>8.1f}%{fmt_num(dd):>14}{dp:>9.1f}%")
        rep.bullet(f"Mean hops: all reachable pairs {s['mean_hops_all_pairs']:.2f}; demand pairs "
                   f"{s['mean_hops_demand_pairs']:.2f}; demand-weighted {s['demand_weighted_hops']:.2f}; "
                   f"top-{TOP_N_PAIRS} pairs {s['mean_hops_top']:.2f}")
        rc = s["rank_corr_demand_hops"]
        rep.bullet("Rank correlation between pair demand and hop distance: "
                   + (f"{rc:+.3f} (positive = busier pairs need longer paths)" if np.isfinite(rc) else "n/a"))

        rep.sub(f"4.4 Top {TOP_N_PAIRS} OD pairs and their cheapest paths")
        for r in pairs.head(TOP_N_PAIRS).itertuples():
            rep.add(f"  #{r.rank:<2} {int(r.origin):>2}->{int(r.destination):<2} demand {fmt_num(r.daily_demand):>9}  "
                    f"{r.path_type:<22} cost {fmt_num(r.shortest_path_cost):>7}  path {r.shortest_path or 'none'}")

        rep.sub("4.5 Link load (all-or-nothing assignment of daily demand to cheapest paths)")
        load = s["edge_load"]
        tot_load = sum(load.values())
        if tot_load > 0:
            ranked = sorted(load.items(), key=lambda kv: -kv[1])
            rep.bullet("Most loaded links: " + ", ".join(f"{a}-{b} ({100 * v / tot_load:.1f}% of link-load)"
                                                         for (a, b), v in ranked[:3]))
            zero = [f"{a}-{b}" for (a, b), v in load.items() if v == 0]
            rep.bullet(f"Links carrying no cheapest-path demand: {zero or 'none'}")
            rep.add("  (This is a diagnostic of where demand concentrates, not a transit assignment model.)")

    # ---------------------------------------------------------------- 5
    rep.section("5. Findings and potential data-generation issues")
    rep.add("Every statement below is computed from the data above; thresholds are set in the CONFIGURATION block.")
    obs = build_observations(files, cross_issues, M, net, nstats)
    for o in obs:
        rep.bullet(o)
    rep.add("")
    rep.add("Limits of this analysis: it describes the demand matrices and network structure. It cannot by itself "
            "show that either one causes poor RL routes -- treat flagged items as hypotheses to test "
            "(e.g. re-run RL with a modified matrix or network).")

    rep.section("6. Output files")
    for p in ["hourly_heatmaps/od_heatmap_00.png ... od_heatmap_23.png", "24_hour_od_dashboard.png",
              "hourly_total_demand.png", "origin_demand_heatmap.png", "destination_demand_heatmap.png",
              "hourly_demand_distribution.png", "od_pair_concentration.png", "mandl_network_demand.png",
              "hourly_demand_summary.csv", "od_pair_demand_summary.csv", "od_demand_analysis_report.txt"]:
        rep.bullet(f"results/od_analysis/{p}")
    rep.save(out_path)


def build_observations(files, cross_issues, M, net, nstats) -> list:
    obs: list[str] = []
    n_issue = sum(len(f.issues) for f in files) + len(cross_issues)
    if n_issue:
        obs.append(f"DATA VALIDATION: {n_issue} problem(s) were found in the OD matrices (section 2). "
                   f"Results below may be affected; fix these first.")
    if M.get("hours_available", 0) == 0:
        return obs + ["No OD matrix could be analysed."]

    if M["zero_hours"]:
        obs.append(f"Hours with exactly zero demand: {', '.join(f'{h:02d}' for h in M['zero_hours'])}. An RL "
                   f"episode over those hours receives no demand signal.")
    if np.isfinite(M["ratio"]):
        if M["ratio"] < FLAT_PROFILE_RATIO:
            obs.append(f"The daily profile is nearly flat (peak/lowest = {M['ratio']:.2f}); there is little "
                       f"time-of-day variation for a time-dependent policy to exploit.")
        else:
            obs.append(f"Peak hour ({M['peak_hour']:02d}:00) carries {M['ratio']:.1f}x the demand of the lowest "
                       f"hour ({M['trough_hour']:02d}:00); local peaks at "
                       f"{', '.join(f'{h:02d}' for h in M['local_peaks']) or 'none'}.")
    else:
        obs.append(f"Lowest hour has zero demand, so the peak/lowest ratio is unbounded (peak "
                   f"{M['peak_hour']:02d}:00).")

    if M["top10_share"] > CONCENTRATION_X * M["uniform_top10_share"]:
        obs.append(f"Demand is highly concentrated: the top {TOP_N_PAIRS} OD pairs hold {M['top10_share']:.1f}% of "
                   f"daily demand vs {M['uniform_top10_share']:.1f}% under uniform demand (Gini {M['gini_pairs']:.2f}). "
                   f"A few OD pairs may dominate the reward signal.")
    else:
        obs.append(f"Demand is spread across pairs: top {TOP_N_PAIRS} pairs hold {M['top10_share']:.1f}% of daily "
                   f"demand (uniform would be {M['uniform_top10_share']:.1f}%; Gini {M['gini_pairs']:.2f}).")

    if M["active_mean"] > 0.9 * N_OFFDIAG:
        obs.append(f"The matrices are dense: on average {M['active_mean']:.0f}/{N_OFFDIAG} OD pairs are active per "
                   f"hour, so every stop pair competes for service; a small route set can only cover part of it.")
    elif M["active_mean"] < 0.3 * N_OFFDIAG:
        obs.append(f"The matrices are sparse: only {M['active_mean']:.0f}/{N_OFFDIAG} OD pairs are active per hour on average.")

    if "cos_min" in M and M["cos_min"] >= COSINE_SIMILAR:
        obs.append(f"The spatial demand pattern is nearly identical in every hour (cosine similarity to the daily "
                   f"pattern >= {M['cos_min']:.3f}; largest single-cell share shift {M.get('max_share_dev_pp', float('nan')):.3f} "
                   f"percentage points). Hours differ almost only in total volume, which suggests the matrices were "
                   f"generated by scaling one base matrix; the best route set then barely changes by hour.")
    elif "cos_min" in M:
        obs.append(f"The spatial pattern changes across hours (cosine similarity to daily pattern between "
                   f"{M['cos_min']:.3f} and {max(M['cosine'].values()):.3f}).")

    if np.isfinite(M["sym_daily"]) and M["sym_daily"] > 0.95:
        if np.isfinite(M["sym_hour_min"]) and M["sym_hour_min"] > 0.95:
            obs.append(f"Flows are almost perfectly symmetric in every hour (correlation with transpose "
                       f"{M['sym_hour_min']:.3f}..{M['sym_hour_max']:.3f}); there is no directional (tidal) pattern.")
        else:
            obs.append(f"Daily flows are almost perfectly symmetric (correlation with transpose {M['sym_daily']:.3f}), "
                       f"but individual hours are less so ({M['sym_hour_min']:.3f}..{M['sym_hour_max']:.3f}); "
                       f"check which hours deviate before concluding anything about directional flows.")
    if M["diag_hours"]:
        obs.append(f"Non-zero diagonal demand exists in {len(M['diag_hours'])} hour(s); it can never be served by a route.")
    if not M.get("integer_like", True):
        obs.append("OD values are non-integers (fractional passengers); fine for expected demand, but check that the "
                   "environment does not assume counts.")
    if M["identical_hours"]:
        obs.append("Some hours have byte-identical matrices (see section 3.5).")
    if M.get("no_origin_stops") or M.get("no_dest_stops"):
        obs.append(f"Stops without any originating demand: {M['no_origin_stops'] or 'none'}; without any arriving "
                   f"demand: {M['no_dest_stops'] or 'none'}.")
    if "top3_origins" in M and (M["top3_origins"][0][1] > 2 * 100 / N_STOPS):
        obs.append(f"Stop {M['top3_origins'][0][0]} generates {M['top3_origins'][0][1]:.1f}% of all trips "
                   f"(uniform = {100 / N_STOPS:.1f}%): demand is hub-dominated.")

    # ---- network ----
    if not net.ok:
        obs.append("NETWORK: the links file could not be analysed (section 4).")
        return obs
    s = nstats
    if net.problems:
        obs.append(f"NETWORK: {len(net.problems)} problem(s) were found while reading the links file (section 4).")
    if s["missing_stops"] or s["isolated"]:
        obs.append(f"NETWORK: stops missing from the links file {s['missing_stops'] or 'none'}; isolated stops "
                   f"{s['isolated'] or 'none'}. Demand to/from these stops cannot be served.")
    if not s["connected"]:
        obs.append(f"NETWORK: the graph is NOT connected ({len(s['components'])} components); "
                   f"{s['n_unreachable_pairs']} demand pairs ({s['unreachable_demand_share']:.1f}% of demand) have no path.")
    else:
        obs.append("NETWORK: the graph is connected and every positive-demand OD pair has a path.")
    if not net.symmetric and (s["n_directed_unreachable"] or not s["strongly_connected"]):
        obs.append(f"NETWORK: if links are directed as listed, {s['n_directed_unreachable']} demand pairs "
                   f"({s['directed_unreachable_share']:.1f}% of demand) lack a path.")
    if s["n_links_undirected"] != 21 or len(net.nodes_in_file) != N_STOPS:
        obs.append(f"NETWORK: the file has {s['n_links_undirected']} undirected links over "
                   f"{len(net.nodes_in_file)} stops, whereas the standard Mandl benchmark has 15 stops and 21 links.")
    bt = {b: (n, pp, dd, dp) for b, n, pp, dd, dp in s["bucket_table"]}
    direct_dp = bt["direct link"][3]
    if np.isfinite(direct_dp):
        obs.append(f"Only {direct_dp:.1f}% of daily demand is between stops joined by a physical link; "
                   f"{100 - direct_dp - (bt['no path'][3] if np.isfinite(bt['no path'][3]) else 0):.1f}% needs a path through "
                   f"intermediate stops (demand-weighted mean {s['demand_weighted_hops']:.2f} hops). Routes must "
                   f"therefore be long or overlapping to serve most demand directly.")
    rc = s["rank_corr_demand_hops"]
    if np.isfinite(rc):
        obs.append(f"Busier OD pairs {'tend to need longer paths' if rc > 0.2 else 'do not tend to need longer paths' if rc < 0.2 and rc > -0.2 else 'tend to be closer together'} "
                   f"(rank correlation {rc:+.2f}); top-{TOP_N_PAIRS} pairs average {s['mean_hops_top']:.2f} hops vs "
                   f"{s['mean_hops_all_pairs']:.2f} for all pairs.")
    return obs


# =============================================================================
# 9. MAIN
# =============================================================================
def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    HEATMAP_DIR.mkdir(parents=True, exist_ok=True)
    log(f"Project root : {PROJECT_ROOT}")
    log(f"Output folder: {OUT_DIR}")

    # ---- load + validate ---------------------------------------------------
    log("[1/6] Loading and validating the 24 OD matrices ...")
    files = [load_od_file(h) for h in range(N_HOURS)]
    for f in files:
        validate_od_file(f)
    cross_issues: list[str] = []
    labelled = [f for f in files if f.matrix is not None and (f.row_labels or f.col_labels)]
    if labelled:
        ref = labelled[0]
        for f in labelled[1:]:
            if (f.row_labels, f.col_labels) != (ref.row_labels, ref.col_labels):
                cross_issues.append(f"stop labels in hour {f.hour:02d} differ from those of hour {ref.hour:02d}")
    layouts = {f.structure for f in files if f.matrix is not None}
    if len(layouts) > 1:
        cross_issues.append("CSV layouts differ between hours (some files have labels, others do not); "
                            "stop order is assumed identical (1..15 by position) in all of them")
    mats = [usable_matrix(f) for f in files]
    valid = [m for m in mats if m is not None]

    net = load_network()
    if not valid:
        log("ERROR: no usable OD matrix found. Writing a minimal report.")
        rep = Report()
        rep.add("No OD matrix could be loaded.")
        for f in files:
            for i in f.issues:
                rep.add(f"hour {f.hour:02d}: {i}")
        rep.save(OUT_DIR / "od_demand_analysis_report.txt")
        return 1

    vmax = max(float(m.max()) for m in valid)
    vmax = vmax if vmax > 0 else 1.0
    integer_like = is_integer_like(valid)
    stack = stack_matrices(mats)

    # ---- tables --------------------------------------------------------------
    log("[2/6] Building summary tables ...")
    hourly = build_hourly_summary(stack)
    pairs = build_pair_summary(stack)

    nstats = None
    if net.ok:
        pairs, nstats, _ = analyse_network(net, pairs)

    # share of each hour's demand carried by the daily top-N pairs
    top_idx = [(int(r.origin) - 1, int(r.destination) - 1) for r in pairs.head(TOP_N_PAIRS).itertuples()]
    totals = np.nansum(stack, axis=(1, 2))
    hourly[f"top{TOP_N_PAIRS}_pairs_pct_of_hour"] = [
        100 * sum(stack[h, o, d] for o, d in top_idx) / totals[h] if totals[h] > 0 else np.nan
        for h in range(N_HOURS)]

    # ---- heatmaps -------------------------------------------------------------
    log("[3/6] Drawing 24 hourly heatmaps ...")
    for h in range(N_HOURS):
        if mats[h] is not None:
            plot_hour_heatmap(mats[h], h, vmax, integer_like, HEATMAP_DIR / f"od_heatmap_{h:02d}.png")
    log("[4/6] Drawing dashboard and demand charts ...")
    plot_dashboard(mats, vmax, OUT_DIR / "24_hour_od_dashboard.png")
    plot_total_demand(hourly, OUT_DIR / "hourly_total_demand.png")

    origin_by_hour = np.full((N_STOPS, N_HOURS), np.nan)  # row sums
    dest_by_hour = np.full((N_STOPS, N_HOURS), np.nan)    # column sums
    for h in range(N_HOURS):
        if mats[h] is not None:
            origin_by_hour[:, h] = mats[h].sum(axis=1)
            dest_by_hour[:, h] = mats[h].sum(axis=0)
    plot_stop_hour_heatmap(origin_by_hour, "Originating passenger demand per stop and hour (row sums of OD matrices)",
                           "Passengers originating", integer_like, OUT_DIR / "origin_demand_heatmap.png")
    plot_stop_hour_heatmap(dest_by_hour, "Arriving passenger demand per stop and hour (column sums of OD matrices)",
                           "Passengers arriving", integer_like, OUT_DIR / "destination_demand_heatmap.png")
    plot_hourly_distribution(hourly, OUT_DIR / "hourly_demand_distribution.png")
    plot_concentration(pairs, stack, OUT_DIR / "od_pair_concentration.png")

    log("[5/6] Drawing network figure ...")
    plot_network(net, pairs if net.ok else None, nstats, stack, OUT_DIR / "mandl_network_demand.png")

    # ---- CSVs + report ----------------------------------------------------------
    log("[6/6] Writing CSV summaries and report ...")
    hourly.to_csv(OUT_DIR / "hourly_demand_summary.csv", index=False, float_format="%.4f")
    pair_out = pairs.copy()
    pair_out.to_csv(OUT_DIR / "od_pair_demand_summary.csv", index=False, float_format="%.4f")
    M = compute_demand_metrics(files, stack, hourly, pairs)
    write_report(files, cross_issues, vmax, hourly, pairs, M, net, nstats,
                 OUT_DIR / "od_demand_analysis_report.txt")

    log(f"Done. Read {OUT_DIR / 'od_demand_analysis_report.txt'} for validation results and findings.")
    return 0


if __name__ == "__main__":
    sys.exit(main())