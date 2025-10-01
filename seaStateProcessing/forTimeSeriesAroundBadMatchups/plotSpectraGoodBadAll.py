#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Plot median PSD curves with IQR shading (Q1–Q3) for "good" vs "bad" matchups
at many TAO sites, saving one PNG per site.

Key features
------------
- Reads precomputed matchup/FFT files per site.
- Splits data by DBSCAN_label (1=good, 0=bad).
- For each PSD variable, plots median with Q1–Q3 shaded band on log–log axes.
- Adds degree symbols in figure title (e.g., "9°S 95°W").
- Robust handling of non-finite/non-positive PSD values on log axes.
- Uses your requested logging format with MPI rank.
"""

from pathlib import Path
from typing import List, Tuple

import sys

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

# ============== SITE GRID ========================
LAT_LIST = [-9, -8, -5, -2, 0, 2, 5, 8, 9]
LON_LIST = [-95, -110, -125, -140, -155, -170, -180, 165]
TASKS: List[Tuple[int, int]] = [(lat, lon) for lat in LAT_LIST for lon in LON_LIST]

# Root folder containing matchup files for all sites
DATA_DIR = Path(
    "/srv/data2/srai_poseidon/srai_poseidon/observation/SatelliteVsBuoy/"
    "downloads/Buoy/TAO_data/WINDS/forAllMatchUpsTseries"
)

# ============== MPI (for rank-aware logs) ========
try:
    # If mpi4py is available, use true rank/size
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
except Exception:
    # Fallback: single-process mode
    rank = 0
    size = 1

# ============== LOGGING ==========================
def log(msg, level='INFO', location=''):
    colors = {'INFO': '\033[94m',
              'OK': '\033[92m',
              'WARN': '\033[93m',
              'ERR': '\033[91m'}
    prefix = f"[Rank {rank}] [{location}] {colors.get(level, '')}[{level}]"
    endc = '\033[0m'
    print(f"{prefix} {msg}{endc}")
    sys.stdout.flush()

# ============== HELPERS ==========================
def format_coord_code(lat: int, lon: int) -> str:
    """
    Build the site code used in filenames, e.g., '009S_095W'.

    Notes
    -----
    - Absolute values are zero-padded to width 3.
    - Hemisphere suffixes: N/S for latitude, E/W for longitude.
    """
    lat_unit = "S" if lat < 0 else "N"
    lon_unit = "W" if lon < 0 else "E"
    return f"{abs(lat):03d}{lat_unit}_{abs(lon):03d}{lon_unit}"

def title_with_degree(lat: int, lon: int) -> str:
    """
    Human-friendly title with degree symbols, e.g., '9°S 95°W'.
    """
    latc = f"{abs(lat)}°{'S' if lat < 0 else 'N'}"
    lonc = f"{abs(lon)}°{'W' if lon < 0 else 'E'}"
    return f"{latc} {lonc}"

def _finite_positive(a: np.ndarray) -> np.ndarray:
    """
    Ensure array is valid for log plotting:
    - Replace non-finite values with NaN.
    - Mask non-positive values (<=0) as NaN.
    """
    a = np.asarray(a, float)
    a[~np.isfinite(a)] = np.nan
    a[a <= 0] = np.nan
    return a

# ============== PLOTTING CORE =====================
def plot_spectra_of_var(
    goodDS: xr.Dataset,
    badDS: xr.Dataset,
    var: str,
    var_unit: str,
    ax: plt.Axes,
) -> None:
    """
    Plot median ± IQR (Q1–Q3) for a single PSD variable.

    Parameters
    ----------
    goodDS, badDS : xr.Dataset
        Datasets filtered to DBSCAN_label == 1 or 0 (already dropped others).
        Must contain a PSD variable `var` with dims ('QS_TIME','cycles_per_hour').
    var : str
        PSD variable name (e.g., 'UWND_PSD').
    var_unit : str
        Signal unit (e.g., 'm/s'); label shows squared unit per cph.
    ax : matplotlib.axes.Axes
        Target axis to draw on.

    Notes
    -----
    - Uses log–log axes.
    - Masks non-positive values for shading/plotting on log scale.
    """
    # Compute median, Q1, Q3 across events/time dimension
    good_med = goodDS[var].median(dim="QS_TIME")
    bad_med  = badDS[var].median(dim="QS_TIME")

    good_q1 = goodDS[var].quantile(0.25, dim="QS_TIME")
    good_q3 = goodDS[var].quantile(0.75, dim="QS_TIME")
    bad_q1  = badDS[var].quantile(0.25, dim="QS_TIME")
    bad_q3  = badDS[var].quantile(0.75, dim="QS_TIME")

    # Align along frequency axis; protects against tiny coord diffs
    good_med, good_q1, good_q3 = xr.align(good_med, good_q1, good_q3, join="inner")
    bad_med,  bad_q1,  bad_q3  = xr.align(bad_med,  bad_q1,  bad_q3,  join="inner")

    # Frequency coordinate (cycles per hour)
    xg = good_med["cycles_per_hour"].values
    xb = bad_med["cycles_per_hour"].values

    # Mask invalid/<=0 values for log plotting
    gq1 = _finite_positive(good_q1.values)
    gq3 = _finite_positive(good_q3.values)
    gmd = _finite_positive(good_med.values)
    bq1 = _finite_positive(bad_q1.values)
    bq3 = _finite_positive(bad_q3.values)
    bmd = _finite_positive(bad_med.values)

    # Good group: shade IQR, median on top
    ax.fill_between(xg, gq1, gq3, color="tab:blue", alpha=0.20, label="Good IQR")
    ax.plot(xg, gmd, color="tab:blue", lw=2.0, label="Good median")

    # Bad group: shade IQR, median on top
    ax.fill_between(xb, bq1, bq3, color="tab:orange", alpha=0.25, label="Bad IQR")
    ax.plot(xb, bmd, color="tab:orange", lw=2.0, label="Bad median")

    # Log–log axes, labels, grid
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("cycles per hour")
    var_label = var.replace("_", " ")
    ax.set_ylabel(fr"{var_label} [({var_unit})$^2$ / cph]")
    ax.grid(True, which="both", alpha=0.25)

def plot_spectra(lat: int, lon: int) -> None:
    """
    Load a site's dataset, split into good/bad groups, and save a 5-panel PSD figure.

    Panels:
    - UWND_PSD, VWND_PSD (m/s)
    - RELH_PSD (%)
    - AIRT_PSD, SST_PSD (°C)

    The output PNG is saved alongside the input NetCDF in DATA_DIR.
    """
    coord_code = format_coord_code(lat, lon)      # e.g., '009S_095W'
    pretty_title = title_with_degree(lat, lon)    # e.g., '9°S 95°W'
    nc_name = f"T_{coord_code}QS_Matchup_allMatchupsTimeSeriesWithFFT.nc"
    nc_path = DATA_DIR / nc_name

    location_tag = coord_code  # used in logs

    if not nc_path.exists():
        log(f"{nc_name} does not exist", level="WARN", location=location_tag)
        return

    log(f"Opening {nc_name}", level="INFO", location=location_tag)
    ds = xr.open_dataset(nc_path)
    try:
        # Split into "good" and "bad" matchups per your DBSCAN labeling
        goodDS = ds.where(ds["DBSCAN_label"] == 1, drop=True)
        badDS  = ds.where(ds["DBSCAN_label"] == 0, drop=True)

        n_good = int(goodDS.dims.get("QS_TIME", 0))
        n_bad  = int(badDS.dims.get("QS_TIME", 0))
        log(f"Good count={n_good}, Bad count={n_bad}", level="INFO", location=location_tag)

        if n_good == 0 or n_bad == 0:
            log("Missing good or bad group; skipping plot.", level="WARN", location=location_tag)
            return

        # Create 5 horizontally arranged panels, shared axes for consistent scaling
        fig, axes = plt.subplots(ncols=5, figsize=(22, 5), sharex=True, sharey=True)

        # Map PSD var names to their signal units (PSD label shows squared)
        var_units = {
            "UWND_PSD": "m/s",
            "VWND_PSD": "m/s",
            "RELH_PSD": "%",
            "AIRT_PSD": r"$\degree$C",
            "SST_PSD":  r"$\degree$C",
        }

        # Draw each panel
        for ax, var in zip(axes, var_units.keys()):
            if var not in ds:
                log(f"Variable '{var}' not found; panel skipped.", level="WARN", location=location_tag)
                continue
            plot_spectra_of_var(goodDS, badDS, var=var, var_unit=var_units[var], ax=ax)

        # One legend for all panels (pulled from the last axis)
        handles, labels = axes[-1].get_legend_handles_labels()
        axes[0].legend(handles, labels, loc="lower left", frameon=False)

        # Title + layout + save
        fig.suptitle(pretty_title, fontsize=14, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.92])

        out_png = DATA_DIR / f"T_{coord_code}_spectra.png"
        fig.savefig(out_png, dpi=120)
        plt.close(fig)
        log(f"Saved figure → {out_png.name}", level="OK", location=location_tag)

    except Exception as e:
        log(f"Plotting failed: {e}", level="ERR", location=location_tag)
    finally:
        # Always close the dataset to free file handles
        ds.close()

# ============== MAIN =============================
def main() -> None:
    """
    Loop over all (lat, lon) tasks and generate a figure per site.

    Notes
    -----
    - In MPI runs, you can shard TASKS yourself (e.g., by rank stepping) if desired.
    - Here we simply iterate all, which is fine for single-rank use.
    """
    log("Starting spectra plotting over sites", level="INFO", location="ALL")
    for lat, lon in TASKS:
        plot_spectra(lat, lon)
    log("All sites processed", level="OK", location="ALL")

if __name__ == "__main__":
    main()

