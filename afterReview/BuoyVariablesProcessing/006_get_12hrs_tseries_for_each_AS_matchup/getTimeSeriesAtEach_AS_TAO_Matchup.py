#!/usr/bin/env python3
"""
Build 12-hour buoy time series around each ASCAT–TAO matchup time.

Overview
--------
For each fixed TAO location (lat, lon), this script:

1. Reads an existing ASCAT–TAO–GLORYS matchup file, which has
   a time coordinate `AS_TIME` (satellite overpass / matchup times).

2. Reads a corresponding buoy file containing 10-minute TAO time
   series of winds / SST / AIRT / RH and their 2-hour statistics.

3. For each matchup time, locates the nearest buoy time within a
   specified tolerance (default 10 minutes).

4. Around that buoy time, extracts a full ±time_window_in_hrs window
   assuming nominal 10-minute sampling, i.e.
       window length = 2 * time_window_in_hrs * 3600 / 600 + 1
   For time_window_in_hrs = 6, this gives a 12-hour window
   (±6 hours) with 73 samples.

   Requirements for a valid window:
   - Entire window lies within the buoy time series.
   - Window length matches the expected number of records.
   - All internal time steps are within a tolerance of the nominal
     600 seconds (10 minutes), allowing for small gaps (±5 minutes).

5. Constructs a 2D buoy dataset with dimensions:
       AS_TIME, TIME_DELTA_SEC
   where TIME_DELTA_SEC is the relative time (in seconds) from the
   matchup time, snapped to the nearest 10-minute multiple.

6. Merges this 2D buoy time series with the 1D matchup dataset
   along AS_TIME and writes the result to:

    ROOT_DIR / "BUOY_TIMESERIES_12HRS_at_ASCAT_TAO_GLORYS_buoy_matchups" /
        f"T_{coord_str}_BUOY_TIMESERIES_12HRS_at_ASCAT_TAO_GLORYS_buoy_matchups.nc"

MPI
---
All (lat, lon) tasks are distributed across MPI ranks using a simple
static partition. Each rank processes its own subset of locations.

Assumptions
-----------
- ASCAT–TAO–GLORYS matchup files exist in MATCH_DIR and have a
  AS_TIME coordinate.
- Buoy time series files exist in BUOY_DIR and have either a "TIME"
  or "time" coordinate naming the buoy timestamps.
- All time variables are convertible to pandas datetimes.
"""

import sys
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from mpi4py import MPI

# =============================================================================
# CONFIGURATION
# =============================================================================

# Fixed TAO buoy locations (lat, lon) and task list
LAT_LIST = [-9, -8, -5, -2, 0, 2, 5, 8, 9]
LON_LIST = [-95, -110, -125, -140, -155, -170, -180, 165]
TASKS = [(lat, lon) for lat in LAT_LIST for lon in LON_LIST]

# Root data directory
ROOT_DIR = Path(
    "/srv/data2/srai_poseidon/srai_poseidon/observation/SatelliteVsBuoy/downloads"
)

# ASCAT–TAO–GLORYS matchup files
METOP_DIR = "MetOP_B"
MATCH_DIR = ROOT_DIR / f"ASCAT_TAO_GLORYS_WAVE_matchups/{METOP_DIR}"
MATCH_FORMAT = "ASCAT_GLORYS_WAVE_10SWINDS_WIND_AIRT_SST_RH_2hrMeanStdDev"

# Buoy 10-minute + 2-hour statistics files
BUOY_DIR = ROOT_DIR / "10SWINDS_10NWINDS_WIND_AIRT_SST_RH_2HR_MEAN_VAR"
BUOY_FORMAT = "ERAslp_density_stressEqWnd_10SWINDS_10NWINDS_WIND_AIRT_SST_RH_2HR_MEAN_VAR"

# Output directory and filename template
OUT_DIR = ROOT_DIR / f"BUOY_TIMESERIES_12HRS_at_ASCAT_TAO_GLORYS_buoy_matchups/{METOP_DIR}"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_FORMAT = f"BUOY_TIMESERIES_12HRS_at_ASCAT_{METOP_DIR}_TAO_GLORYS_buoy_matchups"

# =============================================================================
# MPI SETUP
# =============================================================================

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# =============================================================================
# LOGGING
# =============================================================================


def log(msg: str, level: str = "INFO", location: str = "") -> None:
    """
    Lightweight rank-aware logger with colored level tags.

    Parameters
    ----------
    msg : str
        Message to print.
    level : {'INFO', 'OK', 'WARN', 'ERR'}, optional
        Logging level for color and emphasis (default 'INFO').
    location : str, optional
        Optional location tag (e.g., '09S_095W') for context.
    """
    colors = {
        "INFO": "\033[94m",
        "OK": "\033[92m",
        "WARN": "\033[93m",
        "ERR": "\033[91m",
    }
    prefix = f"[Rank {rank}] [{location}] {colors.get(level, '')}[{level}]"
    endc = "\033[0m"
    print(f"{prefix} {msg}{endc}")
    sys.stdout.flush()


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================


def distribute_tasks(tasks):
    """
    Distribute a flat list of tasks evenly across MPI ranks.

    Parameters
    ----------
    tasks : list
        Full list of tasks (e.g., (lat, lon) tuples).

    Returns
    -------
    list
        Sublist of tasks belonging to this MPI rank.
    """
    n_tasks = len(tasks)
    avg, rem = divmod(n_tasks, size)
    counts = [avg + 1 if r < rem else avg for r in range(size)]
    starts = [sum(counts[:r]) for r in range(size)]
    ends = [start + count for start, count in zip(starts, counts)]
    return tasks[starts[rank]:ends[rank]]


def convert_to_datetime(ds: xr.Dataset, time_var: str = "TIME") -> xr.Dataset:
    """
    Convert a time coordinate/variable in a Dataset to datetime64[ns].

    Uses pandas for robust parsing and then converts to numpy datetime64.
    This keeps xarray happy and ensures consistent time math.

    Parameters
    ----------
    ds : xr.Dataset
        Input dataset.
    time_var : str, optional
        Name of the time coordinate/variable to convert (default 'TIME').

    Returns
    -------
    xr.Dataset
        Dataset with time_var converted to datetime64[ns].

    Raises
    ------
    Exception
        Re-raises any exception after logging an error message.
    """
    try:
        times = pd.to_datetime(ds[time_var].to_numpy())
        # Build datetime64[ns] array from year-month-day-hour-minute-second
        dummy = np.array(
            [datetime(*dt.timetuple()[:6]) for dt in times],
            dtype="datetime64[ns]",
        )
        ds[time_var] = xr.DataArray(dummy, dims=[time_var])
        return ds
    except Exception as e:
        log(f"Failed to convert {time_var} to datetime: {e}", level="ERR")
        raise


def format_coord(lat: float, lon: float) -> str:
    """
    Format latitude and longitude into a TAO-style string: '09S_095W'.

    Parameters
    ----------
    lat : float
        Latitude in degrees (negative for south).
    lon : float
        Longitude in degrees (negative for west).

    Returns
    -------
    str
        Formatted coordinate string, e.g. '09S_095W'.
    """
    lat_unit = "S" if lat < 0 else "N"
    lon_unit = "W" if lon < 0 else "E"
    return f"{abs(lat):02d}{lat_unit}_{abs(lon):03d}{lon_unit}"

def drop_overlapping_data_vars_from_matchups(
    ds_matchups: xr.Dataset,
    ds_buoy: xr.Dataset,
    coord_str: str = "",
    verbose: bool = True,
) -> xr.Dataset:
    """
    Drop overlapping *data variables* from the matchup dataset, while
    automatically protecting all coordinate variables.

    Buoy variables take precedence after merging.

    Parameters
    ----------
    ds_matchups : xr.Dataset
        Satellite / matchup dataset.
    ds_buoy : xr.Dataset
        Buoy dataset (authoritative).
    verbose : bool
        Print dropped variables.

    Returns
    -------
    xr.Dataset
        Matchup dataset with overlapping buoy variables removed.
    """

    # Data variables only (coordinates excluded automatically)
    matchup_vars = set(ds_matchups.data_vars)
    buoy_vars = set(ds_buoy.data_vars)

    # Coordinates to protect (union of both datasets)
    protected_coords = set(ds_matchups.coords) | set(ds_buoy.coords)

    # Overlapping data variables, excluding coordinates
    overlap_vars = sorted(
        (matchup_vars & buoy_vars) - protected_coords
    )

    if verbose:
        if overlap_vars:
            for v in overlap_vars:
                log(f"Dropping {v}", "INFO", location= coord_str)

    if overlap_vars:
        ds_matchups = ds_matchups.drop_vars(overlap_vars)

    return ds_matchups


def match_times(
    ds_matchups: xr.Dataset,
    ds_buoy: xr.Dataset,
    coord_str: str,
    matchup_time_var: str = "AS_TIME",
    buoy_time_var: str = "TIME",
    time_window_in_hrs: int = 6,  # one-sided window ⇒ 12 hours total
    tolerance_sec: int = 600,     # 10 minutes
):
    """
    Match ASCAT–TAO matchup times with buoy times and build 12-hour
    buoy time series around each matched overpass.

    For each matchup time T_as:
      - Find the nearest buoy time T_b within `tolerance_sec`.
      - Extract a full ±time_window_in_hrs window of buoy times around T_b,
        assuming nominal 10-minute sampling.
      - Check that:
          * the window lies fully inside buoy time coverage,
          * the number of buoy samples matches the expected count,
          * consecutive buoy time differences are close to 600 s.

    The buoy time series are stored with coordinates:

        - AS_TIME
        - TIME_DELTA_SEC  (integer seconds relative to T_as,
                           snapped to nearest 10-minute multiple)

    Parameters
    ----------
    ds_matchups : xr.Dataset
        Matchup dataset with time coordinate `matchup_time_var`.
    ds_buoy : xr.Dataset
        Buoy dataset with time coordinate `buoy_time_var`.
    coord_str : str
        TAO-style location string for logging (e.g. '09S_095W').
    matchup_time_var : str, optional
        Name of matchup time coordinate (default 'AS_TIME').
    buoy_time_var : str, optional
        Name of buoy time coordinate (default 'TIME').
    time_window_in_hrs : int, optional
        One-sided time window length in hours (default 6 → 12 hr total).
    tolerance_sec : int, optional
        Maximum allowed difference in seconds between T_as and T_b
        to consider them a valid pair (default 600 s).

    Returns
    -------
    ds_matchups_sel : xr.Dataset or None
        Subset of ds_matchups with only those times that had valid
        buoy windows. None if no valid matches.
    ds_buoy_sel : xr.Dataset or None
        2D buoy dataset with dims (matchup_time_var, TIME_DELTA_SEC),
        or None if no valid matches.
    """
    # Extract base time arrays (assumed already datetime64[ns])
    time_matchups = ds_matchups[matchup_time_var].to_numpy()
    time_buoy = ds_buoy[buoy_time_var].to_numpy()

    # Empty-time checks to avoid index errors downstream
    if len(time_matchups) == 0 or len(time_buoy) == 0:
        log(
            "Empty time array in sat-buoy matchups or buoy data",
            level="ERR",
            location=coord_str,
        )
        return None, None

    # ------------------------------------------------------------------
    # 1) Find time matches within tolerance using two-pointer scan
    # ------------------------------------------------------------------
    indices = []
    i = j = 0
    while i < len(time_matchups) and j < len(time_buoy):
        diff_sec = abs((time_matchups[i] - time_buoy[j]) / np.timedelta64(1, "s"))
        if diff_sec <= tolerance_sec:
            indices.append((i, j))
            i += 1
            j += 1
        elif time_matchups[i] < time_buoy[j]:
            i += 1
        else:
            j += 1

    if not indices:
        log("No time matches found", level="WARN", location=coord_str)
        return None, None

    log(f"{len(indices)} initial time matches found for {len(time_matchups)} AS-TAO matchups ", level="INFO", location=coord_str)

    indices = np.array(indices, dtype=int)
    idx_sat, idx_buoy = indices[:, 0], indices[:, 1]

    # ------------------------------------------------------------------
    # 2) Build ±time_window_in_hrs buoy time series
    # ------------------------------------------------------------------
    # Nominal 10-minute sampling
    dt_nominal = 600  # seconds
    nstep = int(time_window_in_hrs * 3600 / dt_nominal)
    expected_len = 2 * nstep + 1

    tseriesDS_list = []
    kept_k = []

    for k, (isat, ibuoy) in enumerate(zip(idx_sat, idx_buoy)):
        this_time = time_buoy[ibuoy]

        start_idx = ibuoy - nstep
        end_idx = ibuoy + nstep

        # Check full window is inside buoy array
        if start_idx < 0 or end_idx >= len(time_buoy):
            continue

        # Slice buoy data for this window
        sub = ds_buoy.isel({buoy_time_var: slice(start_idx, end_idx + 1)})

        # Require the expected number of records (no missing timestamps at ends)
        if sub.sizes[buoy_time_var] != expected_len:
            continue

        # Check internal gaps: all dt ~ 600 s, allow ±5 min
        t_sub = sub[buoy_time_var].to_numpy()
        dt_sec = np.diff(t_sub) / np.timedelta64(1, "s")
        if not np.all((dt_sec >= dt_nominal - 300) & (dt_sec <= dt_nominal + 300)):
            # Discontinuity in the interior of the window
            continue

        # Create TIME_DELTA_SEC coordinate (integer seconds relative to central matchup time)
        tdelta_sec = (t_sub - this_time) / np.timedelta64(1, "s")
        # Snap to nearest 10-minute multiple
        tdelta_sec = np.round(tdelta_sec / dt_nominal).astype(int) * dt_nominal

        sub = sub.assign_coords({buoy_time_var: tdelta_sec})
        sub = sub.rename({buoy_time_var: "TIME_DELTA_SEC"})

        # Add matchup time as outer dimension
        sub = sub.expand_dims(
            {matchup_time_var: [ds_matchups[matchup_time_var].values[isat]]}
        )

        tseriesDS_list.append(sub)
        kept_k.append(k)

    if not tseriesDS_list:
        log(
            "No complete +/- time_window_in_hrs windows found; nothing to save.",
            level="WARN",
            location=coord_str,
        )
        return None, None

    # Concatenate all buoy time series along matchup_time_var
    allBuoyDS = xr.concat(tseriesDS_list, dim=matchup_time_var)

    # ------------------------------------------------------------------
    # 3) Subset matchups to only those that had valid windows
    # ------------------------------------------------------------------
    kept_k = np.array(kept_k, dtype=int)
    idx_sat_kept = idx_sat[kept_k]

    ds_matchups_sel = ds_matchups.isel({matchup_time_var: idx_sat_kept})

    # Ensure coord alignment
    allBuoyDS = allBuoyDS.assign_coords(
        {matchup_time_var: ds_matchups_sel[matchup_time_var].values}
    )

    log(f"{len(kept_k)} time series for {len(time_matchups)} AS-TAO matchups ", level="INFO", location=coord_str)

    return ds_matchups_sel, allBuoyDS


# =============================================================================
# MAIN PROCESSING PER LOCATION
# =============================================================================


def process_matchup(lat: float, lon: float) -> None:
    """
    Process one TAO location (lat, lon):

    - Load ASCAT–TAO–GLORYS matchup dataset.
    - Load buoy 10-minute/2-hour mean dataset.
    - Ensure each dataset has a suitable time coordinate.
    - Build 12-hour buoy time series around each valid matchup time.
    - Merge matchups and buoy time series, then write to NetCDF.

    Parameters
    ----------
    lat : float
        TAO buoy latitude (deg).
    lon : float
        TAO buoy longitude (deg).
    """
    coord_str = format_coord(lat, lon)

    matchup_file = MATCH_DIR / f"T_{coord_str}_{MATCH_FORMAT}.nc"
    buoy_file = BUOY_DIR / f"T_{coord_str}_{BUOY_FORMAT}.nc"
    out_file = OUT_DIR / f"T_{coord_str}_{OUT_FORMAT}.nc"

    # If output exists, check if it's valid; if so, skip
    if out_file.exists():
        try:
            with xr.open_dataset(out_file, engine="h5netcdf") as ds:
                ds.load()
            log(f"{out_file} already exists and is valid, skipping.", level="INFO", location=coord_str)
            return
        except Exception as e:
            log(
                f"{out_file} is corrupt or unreadable. Deleting and regenerating. Error: {e}",
                level="WARN",
                location=coord_str,
            )
            out_file.unlink()

    # Existence checks for required inputs
    if not matchup_file.exists():
        log(f"Missing matchup file: {matchup_file}", level="WARN", location=coord_str)
        return
    if not buoy_file.exists():
        log(f"Missing buoy file: {buoy_file}", level="WARN", location=coord_str)
        return

    log("Processing", level="INFO", location=coord_str)

    try:
        # Open input datasets
        ds_matchup = xr.open_dataset(matchup_file)
        ds_buoy = xr.open_dataset(buoy_file)

        # Sort matchup dataset by AS_TIME
        if "AS_TIME" not in ds_matchup:
            raise KeyError("Matchup dataset has no 'AS_TIME' coordinate.")
        ds_matchup = ds_matchup.sortby("AS_TIME")
        ds_matchup = convert_to_datetime(ds_matchup, "AS_TIME")

        # Detect and standardize buoy time coordinate name ("TIME" vs "time")
        if "TIME" in ds_buoy.coords or "TIME" in ds_buoy.dims:
            btime_name = "TIME"
        elif "time" in ds_buoy.coords or "time" in ds_buoy.dims:
            btime_name = "time"
        else:
            raise KeyError("Buoy dataset has neither 'TIME' nor 'time' coordinate.")

        ds_buoy = ds_buoy.sortby(btime_name)
        ds_buoy = convert_to_datetime(ds_buoy, btime_name)

        # Normalize to "TIME" for matching
        if btime_name != "TIME":
            ds_buoy = ds_buoy.rename({btime_name: "TIME"})
            btime_name = "TIME"

        # Build 12-hour buoy time series around each matched AS_TIME
        ds_matchup_sel, ds_buoy_sel = match_times(
            ds_matchups=ds_matchup,
            ds_buoy=ds_buoy,
            coord_str=coord_str,
            matchup_time_var="AS_TIME",
            buoy_time_var=btime_name,
            time_window_in_hrs=6,
            tolerance_sec=600,
        )

        if ds_matchup_sel is None or ds_buoy_sel is None:
            # No valid matches or windows at this location
            return

        ds_matchup_sel = drop_overlapping_data_vars_from_matchups(
            ds_matchup_sel,
            ds_buoy_sel,
            coord_str=coord_str,
            verbose=True,
        )

        # Merge AS–TAO–GLORYS (1D AS_TIME) with buoy time series (2D)
        merged = xr.merge([ds_matchup_sel, ds_buoy_sel])

        # Save output with unlimited AS_TIME dimension
        merged.to_netcdf(out_file, unlimited_dims="AS_TIME")
        log(f"Saved to {out_file}", level="OK", location=coord_str)

    except Exception as e:
        log(f"Exception during processing: {e}", level="ERR", location=coord_str)


# =============================================================================
# MAIN DRIVER
# =============================================================================


def main():
    """
    High-level driver:

    - Distribute (lat, lon) tasks across MPI ranks.
    - Each rank runs process_matchup on its subset of locations.
    """
    my_tasks = distribute_tasks(TASKS)
    for lat, lon in my_tasks:
        process_matchup(lat, lon)


if __name__ == "__main__":
    main()
