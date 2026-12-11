#!/usr/bin/env python3
"""
WireMap-utility: Singular Menu-Driven 2D Wi-Fi RSSI Spatial Mapping & Coverage Analyzer.
Supports Direct Run (via run.txt / test_run.txt) and Incremental Run (interactive CLI).
Can be invoked from Terminal or Python IDLE.
"""

import csv
import json
import math
import os
import shutil
import sys
import traceback
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


# ==============================================================================
# GLOBAL CONSTANTS & SESSION STATE
# ==============================================================================
UTILITY_NAME = "WireMap-utility"
DEFAULT_THRESHOLD_DBM = -70.0
JUST_ABOVE_MARGIN_DB = 15.0  # <= 15 units over threshold (-70 to -55 dBm)
GRID_COLS = 8
GRID_ROWS = 7
LOW_COVERAGE_PCT_THRESHOLD = 50.0
MIN_READINGS_PER_ZONE = 10

SESSION_CREATED_PATHS = []


class ExitCommittedError(Exception):
    """Raised when user types 'exit' or 'EXIT' at any prompt."""
    pass


# ==============================================================================
# HELPER FUNCTIONS: INPUT, EXIT, LOGGING, GEOMETRY
# ==============================================================================
def cleanup_session_outputs():
    """Delete logs or outputs created during the aborted session."""
    for path in reversed(SESSION_CREATED_PATHS):
        try:
            if os.path.isfile(path):
                os.remove(path)
            elif os.path.isdir(path):
                shutil.rmtree(path, ignore_errors=True)
        except OSError:
            pass
    SESSION_CREATED_PATHS.clear()


def prompt_user(msg):
    """Wrapper around input() that handles EXIT/exit globally."""
    try:
        val = input(msg).strip()
    except EOFError:
        raise ExitCommittedError()
    if val.lower() == "exit":
        cleanup_session_outputs()
        print("EXIT committed. WIREMAP.")
        raise ExitCommittedError()
    return val


def prompt_yn(msg, allow_blank=False):
    """Prompt for Y/N (case-insensitive). Reprompts on invalid response."""
    while True:
        ans = prompt_user(msg)
        if allow_blank and ans == "":
            return None
        low = ans.lower()
        if low in ("y", "yes"):
            return True
        elif low in ("n", "no"):
            return False
        else:
            print("invalid response.")


def prompt_int(msg, min_val=1, allow_blank=False):
    """Prompt for an integer >= min_val. Reprompts on invalid input."""
    while True:
        ans = prompt_user(msg)
        if allow_blank and ans == "":
            return None
        try:
            num = int(ans)
            if num < min_val:
                print("invalid output.")
                continue
            return num
        except ValueError:
            print("invalid output.")


def shoelace_area(vertices):
    """Calculate polygon area using the Shoelace formula."""
    n = len(vertices)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        x1, y1 = vertices[i]
        x2, y2 = vertices[(i + 1) % n]
        area += (x1 * y2) - (x2 * y1)
    return abs(area) / 2.0


def point_in_polygon(x, y, poly):
    """Ray-casting point-in-polygon check (inclusive of boundary)."""
    n = len(poly)
    if n < 3:
        return False
    # Check boundary / bounding box tolerance first for axis-aligned edges
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        cross = (y - y1) * (x2 - x1) - (x - x1) * (y2 - y1)
        if abs(cross) < 1e-9:
            if min(x1, x2) - 1e-9 <= x <= max(x1, x2) + 1e-9 and min(y1, y2) - 1e-9 <= y <= max(y1, y2) + 1e-9:
                return True
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        intersect = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) if (yj - yi) != 0 else 1e-12) + xi
        )
        if intersect:
            inside = not inside
        j = i
    return inside


def parse_coord_tuple(raw_str, expected_len=2):
    """Parse '(x,y)' or '(x,y,z)' string into tuple of floats."""
    cleaned = raw_str.strip().lstrip("(").rstrip(")")
    parts = [p.strip() for p in cleaned.split(",") if p.strip() != ""]
    if len(parts) != expected_len:
        raise ValueError(f"Expected {expected_len} coordinates, got {len(parts)}")
    vals = [float(p) for p in parts]
    for v in vals:
        if math.isnan(v) or math.isinf(v):
            raise ValueError("Unreal coordinate value")
    return tuple(vals)


# ==============================================================================
# DATA LOADING, VALIDATION & CLEANING
# ==============================================================================
def load_rssi_source(source_input, run_errors):
    """
    Load RSSI dataset from CSV, JSON, or delimited text file (or inline text).
    Validates required columns (x, y, rssi/signal) and normalizes column names.
    """
    raw_df = None
    if os.path.isfile(source_input):
        ext = os.path.splitext(source_input)[1].lower()
        try:
            if ext == ".csv":
                raw_df = pd.read_csv(source_input)
            elif ext == ".json":
                raw_df = pd.read_json(source_input)
            elif ext in (".txt", ".tsv", ".dat"):
                raw_df = pd.read_csv(source_input, sep=None, engine="python")
            else:
                raw_df = pd.read_csv(source_input, sep=None, engine="python")
        except Exception as exc:
            run_errors.append(f"Error reading file {source_input}: {exc}")
            raise
    else:
        raise FileNotFoundError(f"File or path not found: {source_input}")

    # Normalize column names
    col_map = {}
    for c in raw_df.columns:
        cl = str(c).strip().lower()
        if cl in ("x", "x_coord", "pos_x"):
            col_map[c] = "x"
        elif cl in ("y", "y_coord", "pos_y"):
            col_map[c] = "y"
        elif cl in ("z", "z_coord", "floor", "floor_id"):
            col_map[c] = "z"
        elif cl in ("rssi", "signal", "signal_dbm", "dbm", "power"):
            col_map[c] = "rssi"
        elif cl in ("ap", "ap_id", "access_point", "bssid", "ssid"):
            col_map[c] = "ap"
        elif cl in ("zone", "zone_id", "room", "room_id"):
            col_map[c] = "zone_id"
        elif cl in ("sequence", "seq", "id"):
            col_map[c] = "sequence"
        else:
            col_map[c] = cl

    df = raw_df.rename(columns=col_map)
    missing = [req for req in ("x", "y", "rssi") if req not in df.columns]
    if missing:
        raise ValueError(
            f"Missing data column(s): {', '.join(missing)}. "
            "Use tags -x, -y, -z, and/or -rssi."
        )
    return df


def validate_image_file(img_path):
    """Check if image exists and is a valid PNG/JPEG/supported image format."""
    if not img_path or img_path.strip() == "":
        return None
    if not os.path.isfile(img_path):
        raise FileNotFoundError(f"Image file not found: {img_path}")
    try:
        with Image.open(img_path) as im:
            im.verify()
        return img_path
    except Exception as exc:
        raise ValueError(f"Invalid image format for {img_path}: {exc}")


def clean_rssi_dataframe(df, boundary_poly, floor_z=None, run_logs=None, run_errors=None):
    """
    Clean RSSI dataset:
    - Filter by floor_z if 'z' column exists and floor_z is specified
    - Drop NaN / non-numeric x, y, rssi
    - Reject zero or positive RSSI (signal >= 0)
    - Reject points outside boundary_poly (using point-in-polygon)
    Returns (cleaned_df, change_records).
    """
    if run_logs is None:
        run_logs = []
    if run_errors is None:
        run_errors = []

    work = df.copy()
    work["_orig_row"] = work.index + 2  # 1-based CSV row including header

    if "z" in work.columns and floor_z is not None:
        z_num = pd.to_numeric(work["z"], errors="coerce")
        # Keep rows matching floor_z, plus NaN z rows so they get logged as invalid
        work = work[(z_num == float(floor_z)) | (z_num.isna())].copy()

    changes = []

    # Convert numeric columns
    for col in ("x", "y", "rssi"):
        coerced = pd.to_numeric(work[col], errors="coerce")
        bad_mask = coerced.isna()
        if bad_mask.any():
            for r_id in work.loc[bad_mask, "_orig_row"].tolist():
                changes.append((int(r_id), col, "invalid/NaN value removed"))
        work[col] = coerced

    # Drop NaN in x, y, rssi (and z if present)
    req_cols = ["x", "y", "rssi"]
    if "z" in work.columns:
        work["z"] = pd.to_numeric(work["z"], errors="coerce")
        req_cols.append("z")
    nan_mask = work[req_cols].isna().any(axis=1)
    work = work.loc[~nan_mask].copy()

    # Reject positive or zero RSSI (all values supposed to be negative in dBm)
    pos_mask = work["rssi"] >= 0
    if pos_mask.any():
        for r_id in work.loc[pos_mask, "_orig_row"].tolist():
            changes.append((int(r_id), "rssi", "non-negative RSSI (>=0 dBm) rejected"))
        work = work.loc[~pos_mask].copy()

    # Reject coordinates outside boundary polygon
    inside_flags = [
        point_in_polygon(xv, yv, boundary_poly)
        for xv, yv in zip(work["x"].values, work["y"].values)
    ]
    outside_mask = ~np.array(inside_flags, dtype=bool)
    if outside_mask.any():
        for r_id in work.loc[outside_mask, "_orig_row"].tolist():
            changes.append((int(r_id), "x,y", "outside boundary polygon rejected"))
        work = work.loc[~outside_mask].copy()

    work = work.drop(columns=["_orig_row"]).reset_index(drop=True)
    run_logs.append(
        f"Cleaned dataset: {len(work)} valid rows retained, {len(changes)} invalid/out-of-bounds entries removed."
    )
    return work, changes


# ==============================================================================
# ANALYSIS & PLOTTING FUNCTIONS
# ==============================================================================
def compute_rssi_stats(series, threshold=DEFAULT_THRESHOLD_DBM):
    """Compute mean, median, best, least, % under threshold, % just above threshold."""
    if len(series) == 0:
        return {
            "count": 0,
            "mean": float("nan"),
            "median": float("nan"),
            "best": float("nan"),
            "least": float("nan"),
            "pct_under": 0.0,
            "pct_just_above": 0.0,
        }
    arr = np.asarray(series, dtype=float)
    under = np.sum(arr < threshold)
    just_above = np.sum((arr >= threshold) & (arr <= threshold + JUST_ABOVE_MARGIN_DB))
    n = len(arr)
    return {
        "count": int(n),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "best": float(np.max(arr)),
        "least": float(np.min(arr)),
        "pct_under": float(100.0 * under / n),
        "pct_just_above": float(100.0 * just_above / n),
    }


def analyze_grid_zones(df, x_min, x_max, y_min, y_max, threshold=DEFAULT_THRESHOLD_DBM):
    """
    Break map into GRID_COLS x GRID_ROWS grids.
    Compute per-zone reading count, mean RSSI, coverage %, and adequacy.
    """
    x_edges = np.linspace(x_min, x_max, GRID_COLS + 1)
    y_edges = np.linspace(y_min, y_max, GRID_ROWS + 1)

    zones = []
    zone_id = 1
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            x0, x1 = x_edges[c], x_edges[c + 1]
            y0, y1 = y_edges[r], y_edges[r + 1]
            x_cond = (df["x"] >= x0) & (df["x"] <= x1 if c == GRID_COLS - 1 else df["x"] < x1)
            y_cond = (df["y"] >= y0) & (df["y"] <= y1 if r == GRID_ROWS - 1 else df["y"] < y1)
            sub = df.loc[x_cond & y_cond]
            stats = compute_rssi_stats(sub["rssi"], threshold) if len(sub) > 0 else compute_rssi_stats([])
            if len(sub) > 0:
                above_pct = 100.0 * float(np.sum(sub["rssi"] >= threshold)) / len(sub)
            else:
                above_pct = 0.0
            adequate = (len(sub) >= MIN_READINGS_PER_ZONE) and (above_pct >= LOW_COVERAGE_PCT_THRESHOLD)
            zones.append({
                "zone_id": zone_id,
                "row": r + 1,
                "col": c + 1,
                "x0": float(x0),
                "x1": float(x1),
                "y0": float(y0),
                "y1": float(y1),
                "stats": stats,
                "above_threshold_pct": above_pct,
                "adequate": adequate,
            })
            zone_id += 1
    return zones, x_edges, y_edges


def _draw_background(ax, img_path, x_min, x_max, y_min, y_max):
    """Draw floorplan image scaled to [x_min, x_max, y_min, y_max] in physical units."""
    if img_path and os.path.isfile(img_path):
        im = Image.open(img_path).convert("RGB")
        ax.imshow(im, extent=[x_min, x_max, y_min, y_max], aspect="auto", zorder=0, alpha=0.88)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)


def _draw_aps(ax, ap_coords):
    """Overlay AP markers (A, B, C, D) on map plots."""
    if not ap_coords:
        return
    for label, coords in ap_coords.items():
        ax.scatter(
            coords[0],
            coords[1],
            marker="^",
            s=130,
            c="#00FFFF",
            edgecolors="#000000",
            linewidths=1.4,
            zorder=5,
        )
        ax.annotate(
            f"AP {label}",
            (coords[0], coords[1]),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=8.5,
            fontweight="bold",
            color="#000000",
            bbox=dict(boxstyle="round,pad=0.2", fc="#FFFFFF", ec="#000000", alpha=0.85),
            zorder=6,
        )


def plot_spatial_heatmap(df, area_info, out_dir, run_logs):
    """Function 1: Spatial heatmap of RSSI across x,y over floorplan."""
    x_min, x_max = area_info["x_min"], area_info["x_max"]
    y_min, y_max = area_info["y_min"], area_info["y_max"]
    unit = area_info["unit"]
    unit_label = "metres (m)" if unit == "m" else "feet (ft)"
    img_path = area_info.get("image_path")
    ap_coords = area_info.get("ap_coords", {})

    # Aggregate mean RSSI per (x, y) coordinate
    grouped = df.groupby(["x", "y"], as_index=False)["rssi"].mean()

    fig, ax = plt.subplots(figsize=(7.2, 9.2), dpi=180)
    _draw_background(ax, img_path, x_min, x_max, y_min, y_max)

    # Grid-interpolated heatmap overlay with transparency where readings exist
    nx, ny = 32, 42
    xi = np.linspace(x_min, x_max, nx + 1)
    yi = np.linspace(y_min, y_max, ny + 1)
    grid_vals = np.full((ny, nx), np.nan)
    for r in range(ny):
        for c in range(nx):
            m = (
                (grouped["x"] >= xi[c])
                & (grouped["x"] <= xi[c + 1] if c == nx - 1 else grouped["x"] < xi[c + 1])
                & (grouped["y"] >= yi[r])
                & (grouped["y"] <= yi[r + 1] if r == ny - 1 else grouped["y"] < yi[r + 1])
            )
            if m.any():
                grid_vals[r, c] = grouped.loc[m, "rssi"].mean()

    cmap = plt.cm.RdYlGn.copy()
    cmap.set_bad(alpha=0.0)
    mesh = ax.pcolormesh(
        xi,
        yi,
        np.ma.masked_invalid(grid_vals),
        cmap=cmap,
        vmin=-85,
        vmax=-10,
        alpha=0.58,
        zorder=2,
    )
    sc = ax.scatter(
        grouped["x"],
        grouped["y"],
        c=grouped["rssi"],
        cmap="RdYlGn",
        vmin=-85,
        vmax=-10,
        s=32,
        edgecolors="black",
        linewidths=0.4,
        zorder=3,
    )
    cbar = fig.colorbar(mesh, ax=ax, fraction=0.042, pad=0.03)
    cbar.set_label("Mean RSSI (dBm)", fontsize=10)

    _draw_aps(ax, ap_coords)
    ax.set_title(f"{area_info['label']} - Spatial RSSI Heatmap", fontsize=12, fontweight="bold")
    ax.set_xlabel(f"X Coordinate [{unit_label}]", fontsize=10.5)
    ax.set_ylabel(f"Y Coordinate [{unit_label}]", fontsize=10.5)
    ax.grid(True, linestyle="--", alpha=0.35, color="#333333", zorder=1)

    out_path = os.path.join(out_dir, f"{area_info['tag']}_spatial_heatmap.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    SESSION_CREATED_PATHS.append(out_path)
    run_logs.append(f"Saved spatial heatmap: {out_path}")
    return out_path


def plot_grid_coverage_zones(df, zones, x_edges, y_edges, area_info, out_dir, run_logs):
    """Function 2 & 3: Grid coverage and low/no-coverage zones with marked percentages."""
    x_min, x_max = area_info["x_min"], area_info["x_max"]
    y_min, y_max = area_info["y_min"], area_info["y_max"]
    unit = area_info["unit"]
    unit_label = "metres (m)" if unit == "m" else "feet (ft)"
    img_path = area_info.get("image_path")
    ap_coords = area_info.get("ap_coords", {})

    fig, ax = plt.subplots(figsize=(7.2, 9.2), dpi=180)
    _draw_background(ax, img_path, x_min, x_max, y_min, y_max)

    for z in zones:
        cnt = z["stats"]["count"]
        pct = z["above_threshold_pct"]
        if cnt == 0:
            facecolor = (0.85, 0.15, 0.15, 0.45)  # No readings
            label_txt = f"Z{z['zone_id']}\n0%"
        elif not z["adequate"]:
            facecolor = (0.95, 0.55, 0.10, 0.42)  # Inadequate / low coverage
            label_txt = f"Z{z['zone_id']}\n{pct:.0f}%"
        else:
            facecolor = (0.15, 0.72, 0.30, 0.22)  # Adequate
            label_txt = f"Z{z['zone_id']}\n{pct:.0f}%"

        rect = plt.Rectangle(
            (z["x0"], z["y0"]),
            z["x1"] - z["x0"],
            z["y1"] - z["y0"],
            facecolor=facecolor,
            edgecolor="#1E293B",
            linewidth=0.8,
            zorder=2,
        )
        ax.add_patch(rect)
        cx = 0.5 * (z["x0"] + z["x1"])
        cy = 0.5 * (z["y0"] + z["y1"])
        ax.text(
            cx,
            cy,
            label_txt,
            ha="center",
            va="center",
            fontsize=7.2,
            fontweight="bold",
            color="#0F172A",
            zorder=4,
        )

    _draw_aps(ax, ap_coords)
    ax.set_xticks(x_edges)
    ax.set_yticks(y_edges)
    ax.set_title(
        f"{area_info['label']} - Grid Coverage Zones (Thresh: {area_info['threshold']:.0f} dBm)",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_xlabel(f"X Coordinate [{unit_label}]", fontsize=10.5)
    ax.set_ylabel(f"Y Coordinate [{unit_label}]", fontsize=10.5)

    out_path = os.path.join(out_dir, f"{area_info['tag']}_coverage_zones.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    SESSION_CREATED_PATHS.append(out_path)
    run_logs.append(f"Saved coverage zones plot: {out_path}")
    return out_path


def plot_rssi_histogram(df, area_info, out_dir, run_logs):
    """Function 6: Histogram of X->RSSI, Y->readings' count, with threshold vertical line."""
    threshold = area_info["threshold"]
    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=180)
    ax.hist(df["rssi"].values, bins=30, color="#2B5B84", edgecolor="#FFFFFF", alpha=0.88)
    ax.axvline(
        threshold,
        color="#DC2626",
        linestyle="--",
        linewidth=2.0,
        label=f"Bad Signal Threshold ({threshold:.0f} dBm)",
    )
    ax.axvline(
        threshold + JUST_ABOVE_MARGIN_DB,
        color="#D97706",
        linestyle=":",
        linewidth=1.6,
        label=f"Just Above Margin ({threshold + JUST_ABOVE_MARGIN_DB:.0f} dBm)",
    )
    ax.set_title(f"{area_info['label']} - RSSI Distribution Histogram", fontsize=12, fontweight="bold")
    ax.set_xlabel("RSSI (dBm)", fontsize=10.5)
    ax.set_ylabel("Readings Count", fontsize=10.5)
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    out_path = os.path.join(out_dir, f"{area_info['tag']}_rssi_histogram.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    SESSION_CREATED_PATHS.append(out_path)
    run_logs.append(f"Saved RSSI histogram: {out_path}")
    return out_path


def plot_ap_rssi_vs_distance(df, area_info, out_dir, run_logs):
    """Function 7: RSSI vs distance scatter plot for every AP available."""
    ap_coords = area_info.get("ap_coords", {})
    if "ap" not in df.columns or not ap_coords:
        return []

    generated = []
    threshold = area_info["threshold"]
    aps_in_df = sorted(df["ap"].dropna().astype(str).unique().tolist())
    matched_aps = [ap for ap in aps_in_df if ap in ap_coords]
    if not matched_aps:
        return []

    # Create combined 2x2 or individual plots for every AP
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.2), dpi=180)
    axes_flat = axes.flatten()
    colors = ["#1E3A5F", "#2B5B84", "#0D9488", "#B45309"]

    for idx, ap_name in enumerate(matched_aps[:4]):
        ax = axes_flat[idx]
        sub = df[df["ap"].astype(str) == ap_name].copy()
        ax_x, ax_y = ap_coords[ap_name][0], ap_coords[ap_name][1]
        dists = np.hypot(sub["x"].values - ax_x, sub["y"].values - ax_y)
        # Sample if very large for clean scatter rendering while preserving trend
        if len(dists) > 3500:
            rng = np.random.default_rng(42)
            sel = rng.choice(len(dists), size=3500, replace=False)
            d_plot = dists[sel]
            r_plot = sub["rssi"].values[sel]
        else:
            d_plot = dists
            r_plot = sub["rssi"].values

        ax.scatter(d_plot, r_plot, s=10, alpha=0.32, color=colors[idx % len(colors)], edgecolors="none")
        # Linear trend line
        if len(dists) > 1:
            coeffs = np.polyfit(dists, sub["rssi"].values, 1)
            d_line = np.linspace(0, float(np.max(dists)), 100)
            ax.plot(d_line, np.polyval(coeffs, d_line), color="#111827", linewidth=1.6, label=f"Slope: {coeffs[0]:.2f} dBm/m")
        ax.axhline(threshold, color="#DC2626", linestyle="--", linewidth=1.2, label=f"Thresh {threshold:.0f} dBm")
        ax.set_title(f"AP {ap_name} @ ({ax_x:g}, {ax_y:g}) | n={len(sub)}", fontsize=10.5, fontweight="bold")
        ax.set_xlabel(f"Distance from AP {ap_name} ({area_info['unit']})", fontsize=9.5)
        ax.set_ylabel("RSSI (dBm)", fontsize=9.5)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower left", fontsize=8)

    for j in range(len(matched_aps), 4):
        axes_flat[j].axis("off")

    fig.suptitle(f"{area_info['label']} - RSSI vs. Distance per Access Point", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = os.path.join(out_dir, f"{area_info['tag']}_ap_rssi_vs_distance.png")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    SESSION_CREATED_PATHS.append(out_path)
    run_logs.append(f"Saved AP RSSI vs Distance plot: {out_path}")
    generated.append(out_path)
    return generated


def print_cli_summary(df, zones, area_info, threshold):
    """Print whole-map and zonewise statistics to CLI."""
    whole_stats = compute_rssi_stats(df["rssi"], threshold)
    measured_zones = sum(1 for z in zones if z["stats"]["count"] > 0)
    adequate_zones = sum(1 for z in zones if z["adequate"])
    inadequate_zones = len(zones) - adequate_zones
    total_zones = len(zones)
    measured_pct = 100.0 * measured_zones / total_zones if total_zones else 0.0
    adequate_pct = 100.0 * adequate_zones / total_zones if total_zones else 0.0

    print("\n" + "=" * 68)
    print(f"ANALYSIS RESULTS: {area_info['label']}")
    print(f"Boundary Area (Shoelace): {area_info['area']:.2f} sq. {area_info['unit']}")
    print(f"Total Valid Readings: {whole_stats['count']}")
    print(f"Mean RSSI: {whole_stats['mean']:.2f} dBm | Median RSSI: {whole_stats['median']:.2f} dBm")
    print(f"Best RSSI: {whole_stats['best']:.2f} dBm | Least RSSI: {whole_stats['least']:.2f} dBm")
    print(
        f"% Under Threshold (< {threshold:.1f} dBm): {whole_stats['pct_under']:.2f}% | "
        f"% Just Above ({threshold:.1f} to {threshold + JUST_ABOVE_MARGIN_DB:.1f} dBm): {whole_stats['pct_just_above']:.2f}%"
    )
    print(
        f"Grid Zones: {total_zones} total | {measured_zones} measured ({measured_pct:.1f}%) | "
        f"{adequate_zones} adequate ({adequate_pct:.1f}%) | {inadequate_zones} inadequate/no-cover"
    )
    print("-" * 68)
    print("Zonewise Summary (first 12 and any inadequate zones):")
    for z in zones:
        st = z["stats"]
        if z["zone_id"] <= 12 or not z["adequate"]:
            status_str = "ADEQUATE" if z["adequate"] else ("NO DATA" if st["count"] == 0 else "LOW COVER")
            mean_str = f"{st['mean']:.1f}" if st["count"] > 0 else "N/A"
            print(
                f"  Zone {z['zone_id']:2d} [{status_str:9s}] | n={st['count']:5d} | "
                f"mean={mean_str:>6s} dBm | >=thresh={z['above_threshold_pct']:5.1f}%"
            )
    print("=" * 68)
    return whole_stats, {
        "total_zones": total_zones,
        "measured_zones": measured_zones,
        "measured_pct": measured_pct,
        "adequate_zones": adequate_zones,
        "adequate_pct": adequate_pct,
        "inadequate_zones": inadequate_zones,
    }


def run_menu_functions(areas, base_out_dir, run_logs, run_errors, default_automated=False):
    """Execute manual or automated menu-driven analysis functions across all areas."""
    if default_automated:
        mode = "automated"
        print("\nProceeding with default automated run across all parsed areas...")
    else:
        while True:
            ans = prompt_user("manual, or automated? [manual/automated]: ").lower()
            if ans in ("manual", "m"):
                mode = "manual"
                break
            elif ans in ("automated", "a"):
                mode = "automated"
                break
            else:
                print("invalid response.")

    menu_options = (
        "\n--- WireMap-utility Analysis Menu ---\n"
        "1. Spatial RSSI Heatmap (over floorplan if supplied)\n"
        "2. Grid Coverage & Low/No-Coverage Zones Plot\n"
        "3. Whole-Map & Zonewise RSSI Statistics (CLI)\n"
        "4. RSSI Distribution Histogram\n"
        "5. AP RSSI vs Distance Scatter Plots\n"
        "6. Run ALL Functions\n"
        "0. Done / Return\n"
    )

    for area in areas:
        df = area["df"]
        out_dir = area["out_dir"]
        os.makedirs(out_dir, exist_ok=True)
        SESSION_CREATED_PATHS.append(out_dir)

        # Save cleaned CSV
        cleaned_csv = os.path.join(out_dir, f"{area['tag']}_cleaned_rssi.csv")
        df.to_csv(cleaned_csv, index=False)
        SESSION_CREATED_PATHS.append(cleaned_csv)
        run_logs.append(f"Saved cleaned CSV: {cleaned_csv}")

        zones, x_edges, y_edges = analyze_grid_zones(
            df, area["x_min"], area["x_max"], area["y_min"], area["y_max"], area["threshold"]
        )

        if mode == "automated":
            print_cli_summary(df, zones, area, area["threshold"])
            plot_spatial_heatmap(df, area, out_dir, run_logs)
            plot_grid_coverage_zones(df, zones, x_edges, y_edges, area, out_dir, run_logs)
            plot_rssi_histogram(df, area, out_dir, run_logs)
            plot_ap_rssi_vs_distance(df, area, out_dir, run_logs)
            print(f"[SUCCESS] Automated analysis completed for {area['label']} -> {out_dir}")
        else:
            while True:
                print(menu_options)
                choice = prompt_user(f"Select option for {area['label']} [0-6]: ")
                if choice == "0":
                    break
                elif choice == "1":
                    plot_spatial_heatmap(df, area, out_dir, run_logs)
                    print("[SUCCESS] Spatial heatmap generated.")
                elif choice == "2":
                    plot_grid_coverage_zones(df, zones, x_edges, y_edges, area, out_dir, run_logs)
                    print("[SUCCESS] Coverage zones plot generated.")
                elif choice == "3":
                    print_cli_summary(df, zones, area, area["threshold"])
                elif choice == "4":
                    plot_rssi_histogram(df, area, out_dir, run_logs)
                    print("[SUCCESS] RSSI histogram generated.")
                elif choice == "5":
                    res = plot_ap_rssi_vs_distance(df, area, out_dir, run_logs)
                    if res:
                        print("[SUCCESS] AP RSSI vs distance scatter plot generated.")
                    else:
                        print("No AP coordinates/column available for scatter plot.")
                elif choice == "6":
                    print_cli_summary(df, zones, area, area["threshold"])
                    plot_spatial_heatmap(df, area, out_dir, run_logs)
                    plot_grid_coverage_zones(df, zones, x_edges, y_edges, area, out_dir, run_logs)
                    plot_rssi_histogram(df, area, out_dir, run_logs)
                    plot_ap_rssi_vs_distance(df, area, out_dir, run_logs)
                    print(f"[SUCCESS] All outputs generated for {area['label']}.")
                else:
                    print("invalid response.")


# ==============================================================================
# DIRECT RUN PARSER (run.txt / test_run.txt)
# ==============================================================================
def parse_run_file(filepath):
    """
    Parse structured Direct Run file (test_run.txt / run.txt).
    Supports keys: BUILDINGS, FLOORS, ROOMS, UNITS, THRESHOLD,
    RSSI_B1_F1_..., IMG_B1_F1_..., POLY_B1_F1_..., AP_B1_F1_...
    """
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Run file not found: {filepath}")

    config = {
        "buildings": 1,
        "floors": 1,
        "rooms": 0,
        "unit": "m",
        "threshold": DEFAULT_THRESHOLD_DBM,
        "rssi": {},
        "images": {},
        "polygons": {},
        "aps": {},
    }

    with open(filepath, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if ":" not in line:
                continue
            key, val = line.split(":", 1)
            key = key.strip()
            val = val.strip()
            ku = key.upper()

            if ku == "BUILDINGS":
                config["buildings"] = int(val)
            elif ku == "FLOORS":
                config["floors"] = int(val)
            elif ku == "ROOMS":
                config["rooms"] = int(val) if val != "" else 0
            elif ku == "UNITS":
                u = val.lower()
                if u in ("m", "metre", "metres", "meter", "meters"):
                    config["unit"] = "m"
                elif u in ("ft", "foot", "feet"):
                    config["unit"] = "ft"
                else:
                    raise ValueError(f"Invalid unit in run file: {val}")
            elif ku == "THRESHOLD":
                config["threshold"] = float(val)
            elif ku.startswith("RSSI_"):
                tag = ku[5:]
                config["rssi"][tag] = val
            elif ku.startswith("IMG_"):
                tag = ku[4:]
                config["images"][tag] = val
            elif ku.startswith("POLY_"):
                tag = ku[5:]
                pts = [parse_coord_tuple(p.strip(), 2) for p in val.split(";") if p.strip()]
                config["polygons"][tag] = pts
            elif ku.startswith("AP_"):
                tag = ku[3:]
                ap_dict = {}
                if val:
                    for item in val.split(";"):
                        item = item.strip()
                        if not item:
                            continue
                        if "=" in item:
                            ap_name, coord_str = item.split("=", 1)
                            ap_name = ap_name.strip()
                        else:
                            ap_name = str(len(ap_dict) + 1)
                            coord_str = item
                        cleaned = coord_str.strip().lstrip("(").rstrip(")")
                        parts = [float(x.strip()) for x in cleaned.split(",")]
                        ap_dict[ap_name] = tuple(parts)
                config["aps"][tag] = ap_dict
    return config


def execute_direct_run(run_logs, run_errors):
    """Handle Direct Run flow (test_run.txt or custom run.txt)."""
    is_test = prompt_yn(
        "test mode yes or no? (if no, PLEASE ensure test_run.txt is in the same directory as this program.[y/n]: "
    )
    if is_test:
        print("beginning test run.")
        run_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_run.txt")
        if not os.path.isfile(run_file):
            run_file = "test_run.txt"
    else:
        while True:
            run_file = prompt_user("Enter path to run.txt file: ")
            if os.path.isfile(run_file):
                break
            err_msg = f"file not found: {run_file}"
            print(err_msg)
            run_errors.append(err_msg)

    try:
        cfg = parse_run_file(run_file)
    except Exception as exc:
        run_errors.append(f"Failed parsing {run_file}: {exc}")
        raise

    base_dir = os.path.dirname(os.path.abspath(run_file))
    out_root = os.path.join(os.getcwd(), "outputs")
    os.makedirs(out_root, exist_ok=True)
    SESSION_CREATED_PATHS.append(out_root)

    areas = []
    for b in range(1, cfg["buildings"] + 1):
        for f_idx in range(1, cfg["floors"] + 1):
            r_count = cfg["rooms"] if cfg["rooms"] > 0 else 1
            for r_idx in range(1, r_count + 1):
                tag = f"B{b}_F{f_idx}" if cfg["rooms"] == 0 else f"B{b}_F{f_idx}_R{r_idx}"
                if tag not in cfg["rssi"]:
                    # Also check B{b}_F{f_idx} fallback if rooms share a sheet
                    fallback_tag = f"B{b}_F{f_idx}"
                    rssi_raw = cfg["rssi"].get(fallback_tag, "")
                else:
                    rssi_raw = cfg["rssi"][tag]
                if not rssi_raw:
                    raise ValueError(f"Missing RSSI path for {tag} in {run_file}")

                rssi_path = rssi_raw if os.path.isabs(rssi_raw) else os.path.join(base_dir, rssi_raw)
                raw_df = load_rssi_source(rssi_path, run_errors)

                img_raw = cfg["images"].get(tag, cfg["images"].get(f"B{b}_F{f_idx}", ""))
                img_path = ""
                if img_raw:
                    cand = img_raw if os.path.isabs(img_raw) else os.path.join(base_dir, img_raw)
                    img_path = validate_image_file(cand)

                poly = cfg["polygons"].get(tag, cfg["polygons"].get(f"B{b}_F{f_idx}", []))
                if len(poly) < 3:
                    raise ValueError(f"Polygon for {tag} needs at least 3 vertices.")
                area_val = shoelace_area(poly)

                cleaned_df, changes = clean_rssi_dataframe(
                    raw_df, poly, floor_z=f_idx, run_logs=run_logs, run_errors=run_errors
                )
                print(
                    f"[{tag}] all inputs accepted. Data was cleaned. "
                    f"({len(changes)} invalid/out-of-bounds entries removed; area={area_val:.2f} sq. {cfg['unit']})"
                )

                xs = [p[0] for p in poly]
                ys = [p[1] for p in poly]
                sub_out = os.path.join(
                    out_root,
                    f"B{b}_primary",
                    f"F{f_idx}_secondary",
                    *([] if cfg["rooms"] == 0 else [f"R{r_idx}_tertiary"]),
                )
                areas.append({
                    "tag": tag,
                    "label": f"Building {b}, Floor {f_idx}" + ("" if cfg["rooms"] == 0 else f", Room {r_idx}"),
                    "df": cleaned_df,
                    "poly": poly,
                    "area": area_val,
                    "x_min": min(xs),
                    "x_max": max(xs),
                    "y_min": min(ys),
                    "y_max": max(ys),
                    "unit": cfg["unit"],
                    "threshold": cfg["threshold"],
                    "image_path": img_path,
                    "ap_coords": cfg["aps"].get(tag, cfg["aps"].get(f"B{b}_F{f_idx}", {})),
                    "out_dir": sub_out,
                })

    run_menu_functions(areas, out_root, run_logs, run_errors, default_automated=True)
    return out_root


# ==============================================================================
# INCREMENTAL RUN INTERACTIVE FLOW
# ==============================================================================
def execute_incremental_run(run_logs, run_errors):
    """Handle full interactive Incremental Run flow."""
    print("\nNote: This system works only with 2D maps.")
    n_buildings = prompt_int("No. of buildings, or Primary Zones in consideration: ", min_val=1)
    n_floors = prompt_int("No. of floors, or Secondary Zones in consideration: ", min_val=1)
    n_rooms = prompt_int(
        "No. of rooms, or tertiary zones in consideration (leave blank if not applicable): ",
        min_val=1,
        allow_blank=True,
    )
    rooms_per_floor = n_rooms if n_rooms is not None else 0

    out_root = os.path.join(os.getcwd(), "outputs")
    os.makedirs(out_root, exist_ok=True)
    SESSION_CREATED_PATHS.append(out_root)

    areas = []
    stop_early = False

    for b in range(1, n_buildings + 1):
        if stop_early:
            break
        for f_idx in range(1, n_floors + 1):
            if stop_early:
                break
            r_loop = rooms_per_floor if rooms_per_floor > 0 else 1
            for r_idx in range(1, r_loop + 1):
                tag = f"B{b}_F{f_idx}" if rooms_per_floor == 0 else f"B{b}_F{f_idx}_R{r_idx}"
                r_label = "N/A" if rooms_per_floor == 0 else str(r_idx)
                print(f"\n--- Input Map for B{b}(primary), F{f_idx}(secondary), R{r_label}(tertiary) ---")

                # 1. RSSI data
                while True:
                    src = prompt_user(
                        f"Enter RSSI-Coords listing path for B{b}, F{f_idx}, R{r_label}: "
                    )
                    try:
                        raw_df = load_rssi_source(src, run_errors)
                        print("valid")
                        print("data processed.")
                        break
                    except FileNotFoundError as exc:
                        print(f"file not found: {exc}")
                        run_errors.append(str(exc))
                    except Exception as exc:
                        print(f"Error: {exc}")
                        run_errors.append(str(exc))

                # 2. Floorplan image
                img_path = ""
                if prompt_yn(f"Have a map of B{b}, F{f_idx}, and R{r_label}? [y/n]: "):
                    while True:
                        img_in = prompt_user(
                            "Enter map in PNG/JPEG format (optional, leave blank to skip): "
                        )
                        if img_in == "":
                            break
                        try:
                            img_path = validate_image_file(img_in)
                            print("valid")
                            break
                        except Exception as exc:
                            print(f"invalid image: {exc}")
                            run_errors.append(str(exc))

                # 3. Access Points
                ap_coords = {}
                has_aps = prompt_yn("Got Access Points? (optional) [y/n]: ", allow_blank=True)
                if has_aps:
                    ap_count = prompt_int("How many?: ", min_val=1)
                    for ap_i in range(1, ap_count + 1):
                        ap_name = prompt_user(f"Label for AP {ap_i} (e.g. A, B, C, D): ") or str(ap_i)
                        while True:
                            coord_in = prompt_user(
                                f"Coordinates of AP {ap_name}, enter in parentheses (x,y) (z=fixed at floor {f_idx}): "
                            )
                            try:
                                ax, ay = parse_coord_tuple(coord_in, 2)
                                ap_coords[ap_name] = (ax, ay, float(f_idx))
                                break
                            except ValueError:
                                print("invalid output.")

                # 4. Units & Polygon vertices
                while True:
                    unit_in = prompt_user("Enter unit of distance, feet or metres [ft/m]: ").lower()
                    if unit_in in ("ft", "m"):
                        break
                    print("invalid response.")

                v_count = prompt_int("Enter vertex count (min 3): ", min_val=3)
                poly = []
                for v_i in range(1, v_count + 1):
                    while True:
                        v_in = prompt_user(
                            f"Enter vertex {v_i} in brackets (x,y) (z={f_idx}): "
                        )
                        try:
                            vx, vy = parse_coord_tuple(v_in, 2)
                            poly.append((vx, vy))
                            break
                        except ValueError:
                            print("invalid output.")

                area_val = shoelace_area(poly)
                cleaned_df, changes = clean_rssi_dataframe(
                    raw_df, poly, floor_z=f_idx, run_logs=run_logs, run_errors=run_errors
                )
                print(
                    f"all inputs accepted. Data was cleaned. "
                    f"({len(changes)} entries modified/removed; Polygon area = {area_val:.2f} sq. {unit_in})"
                )
                print(f"map {len(areas) + 1} added.")

                xs = [p[0] for p in poly]
                ys = [p[1] for p in poly]
                sub_out = os.path.join(
                    out_root,
                    f"B{b}_primary",
                    f"F{f_idx}_secondary",
                    *([] if rooms_per_floor == 0 else [f"R{r_idx}_tertiary"]),
                )
                areas.append({
                    "tag": tag,
                    "label": f"Building {b}, Floor {f_idx}" + ("" if rooms_per_floor == 0 else f", Room {r_idx}"),
                    "df": cleaned_df,
                    "poly": poly,
                    "area": area_val,
                    "x_min": min(xs),
                    "x_max": max(xs),
                    "y_min": min(ys),
                    "y_max": max(ys),
                    "unit": unit_in,
                    "threshold": DEFAULT_THRESHOLD_DBM,
                    "image_path": img_path,
                    "ap_coords": ap_coords,
                    "out_dir": sub_out,
                })

                # Check if more areas remain and any dimension > 1
                total_expected = n_buildings * n_floors * r_loop
                if len(areas) < total_expected and (n_buildings > 1 or n_floors > 1 or rooms_per_floor > 1):
                    while True:
                        cont = prompt_user(
                            "Start input for next area, or proceed to menu-driven analysis? [1/2]: "
                        )
                        if cont == "1":
                            break
                        elif cont == "2":
                            stop_early = True
                            break
                        else:
                            print("invalid response.")

    run_menu_functions(areas, out_root, run_logs, run_errors, default_automated=False)
    return out_root


# ==============================================================================
# LOGGING & MAIN ENTRY POINT
# ==============================================================================
def write_run_logs(out_root, run_logs, run_errors):
    """Write per-run execution log and error log inside outputs folder."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(out_root, f"run_log_{ts}.txt")
    err_path = os.path.join(out_root, f"error_log_{ts}.txt")
    with open(log_path, "w", encoding="utf-8") as lf:
        lf.write(f"=== {UTILITY_NAME} Run Log ({ts}) ===\n")
        for line in run_logs:
            lf.write(line + "\n")
    with open(err_path, "w", encoding="utf-8") as ef:
        ef.write(f"=== {UTILITY_NAME} Error Log ({ts}) ===\n")
        if not run_errors:
            ef.write("No errors recorded during this run.\n")
        else:
            for err in run_errors:
                ef.write(err + "\n")
    SESSION_CREATED_PATHS.extend([log_path, err_path])
    print(f"Run log saved: {log_path}")
    print(f"Error log saved: {err_path}")


def main():
    print("=" * 68)
    print(f"Utility Name: {UTILITY_NAME}")
    print(
        "Scope: 2D Wi-Fi RSSI spatial heatmap, grid coverage analysis, "
        "threshold statistics, histogram, and AP distance-attenuation plotting."
    )
    print("(When prompted, respond yes/no as required, or type 'exit' to exit.)")
    print("=" * 68)

    while True:
        SESSION_CREATED_PATHS.clear()
        run_logs = []
        run_errors = []
        try:
            start_ok = prompt_yn("Start?[y/n]: ")
            if not start_ok:
                continue

            while True:
                mode_ans = prompt_user("Direct Run OR Incremental Run? [d/i]: ").lower()
                if mode_ans in ("d", "direct"):
                    out_root = execute_direct_run(run_logs, run_errors)
                    break
                elif mode_ans in ("i", "incremental"):
                    out_root = execute_incremental_run(run_logs, run_errors)
                    break
                else:
                    print("invalid response.")

            write_run_logs(out_root, run_logs, run_errors)
            again = prompt_yn("start new session? N to exit [y/n]: ")
            if not again:
                print("Exiting WireMap-utility. Goodbye.")
                break

        except ExitCommittedError:
            break
        except Exception as exc:
            err_detail = f"Unhandled exception: {exc}\n{traceback.format_exc()}"
            run_errors.append(err_detail)
            print(f"Error occurred: {exc}")
            out_root = os.path.join(os.getcwd(), "outputs")
            os.makedirs(out_root, exist_ok=True)
            write_run_logs(out_root, run_logs, run_errors)
            try:
                again = prompt_yn("start new session? N to exit [y/n]: ")
                if not again:
                    break
            except ExitCommittedError:
                break


if __name__ == "__main__":
    main()