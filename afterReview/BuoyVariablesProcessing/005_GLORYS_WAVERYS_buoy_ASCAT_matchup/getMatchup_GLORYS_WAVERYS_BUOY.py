import sys
import os
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from mpi4py import MPI

# ============== CONFIGURATION =====================
# Define fixed TAO buoy locations and build a flat task list (one per lat/lon).
LAT_LIST = [-9, -8, -5, -2, 0, 2, 5, 8, 9]
LON_LIST = [-95, -110, -125, -140, -155, -170, -180, 165]
TASKS = [(lat, lon) for lat in LAT_LIST for lon in LON_LIST]

# Root data directory
ROOT_DIR = Path("/srv/data2/srai_poseidon/srai_poseidon/observation/SatelliteVsBuoy/downloads")

# ASCAT–TAO matchup files (already produced by a previous script)
METOP_DIR = 'MetOP_A'
BUOY_AS_MATCH_DIR = ROOT_DIR / f"ASCAT_TAO_matchups/{METOP_DIR}/ASCAT_10NWINDS_WIND_AIRT_SST_RH_2HR_MEAN_VAR"
BUOY_AS_MATCH_FORMAT = "ASCAT_10NWINDS_WIND_AIRT_SST_RH_2hrMeanStdDev"

# Wave reanalysis files (one per TAO location)
WAVE_DIR = ROOT_DIR / "WaveReanalysis"
# NOTE: no leading underscore, filenames look like T_09S_095W_waveReanalysis_xarr.nc
WAVE_FORMAT = "waveReanalysis_xarr"

# GLORYS ocean reanalysis files (one per TAO location)
GLORYS_DIR = ROOT_DIR / "oceanReanalysis"
GLORYS_FORMAT = "oceanReanalysis_xarr"

# Output directory for combined ASCAT–TAO–GLORYS–wave matchups
OUT_DIR = ROOT_DIR / f"ASCAT_TAO_GLORYS_WAVE_matchups/{METOP_DIR}"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_FORMAT = "ASCAT_GLORYS_WAVE_10NWINDS_WIND_AIRT_SST_RH_2hrMeanStdDev"

# ============== MPI SETUP ========================
# Standard MPI communicator and rank/size
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# ============== LOGGING ==========================
def log(msg, level="INFO", location=""):
    """
    Lightweight rank-aware logger with colored level tags.

    Parameters
    ----------
    msg : str
        Message to print.
    level : {'INFO', 'OK', 'WARN', 'ERR'}
        Logging level for coloring / emphasis.
    location : str
        Optional location tag, e.g. '09S_095W'.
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


# ============== HELPERS ==========================

def distribute_tasks(tasks):
    """
    Distribute a flat list of tasks evenly across MPI ranks.

    Returns the sublist belonging to the current rank.
    """
    avg, rem = divmod(len(tasks), size)
    counts = [avg + 1 if r < rem else avg for r in range(size)]
    starts = [sum(counts[:r]) for r in range(size)]
    ends = [start + count for start, count in zip(starts, counts)]
    return tasks[starts[rank]:ends[rank]]


def convert_to_datetime(ds, time_var="TIME"):
    """
    Convert a time coordinate/variable in a Dataset to datetime64[ns].

    Uses pandas for robust parsing and then converts to numpy datetime64.
    This keeps xarray happy and ensures consistent time math.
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


def format_coord(lat, lon):
    """
    Format latitude and longitude into a TAO-style string: '009S_095W'.
    """
    lat_unit = "S" if lat < 0 else "N"
    lon_unit = "W" if lon < 0 else "E"
    return f"{abs(lat):02d}{lat_unit}_{abs(lon):03d}{lon_unit}"


def match_times(
    ds_matchups,
    ds_wave,
    ds_glorys,
    coord_str,
    wave_time_var="time",
    wave_lat_var="latitude",
    wave_lon_var="longitude",
    glorys_time_var="time",
    glorys_lat_var="latitude",
    glorys_lon_var="longitude",
    tolerance_wave_insecs=10800,   # three hours
    tolerance_glorys_insecs=86400  # one day
):
    """
    Match wave and GLORYS time series to AS_TIME in the AS–TAO matchup dataset.

    Strategy
    --------
    - Standardize time/lat/lon names for wave and GLORYS.
    - Use a one-pass, two-pointer style approach along time:
        * For each AS_TIME, find the closest wave/GLORYS time that is
          within +/- tolerance/2.
        * Record indices and set fillNaN_* flags when out of tolerance.
    - Return wave and GLORYS Datasets reindexed on AS_TIME, with original
      times kept in WAVE_TIME and GLORYS_TIME variables.
    """
    # Standardize coordinate names for wave
    ds_wave = ds_wave.rename(
        {
            wave_time_var: "WAVE_TIME",
            wave_lat_var: "WAVE_LAT",
            wave_lon_var: "WAVE_LON",
        }
    )

    # Standardize coordinate names for GLORYS
    ds_glorys = ds_glorys.rename(
        {
            glorys_time_var: "GLORYS_TIME",
            glorys_lat_var: "GLORYS_LAT",
            glorys_lon_var: "GLORYS_LON",
        }
    )

    # Extract base time arrays
    time_matchups = ds_matchups["AS_TIME"].to_numpy()
    time_wave = ds_wave["WAVE_TIME"].to_numpy()
    # GLORYS time is shifted by +12 h to represent daily mid-point, etc.
    time_glorys = ds_glorys["GLORYS_TIME"].to_numpy() + np.timedelta64(12, "h")

    # Flags to mark where we *don't* have acceptable matches
    ds_matchups["fillNaN_wave"] = xr.DataArray(
        np.zeros(len(time_matchups), dtype=int),
        dims=["AS_TIME"],
    )
    ds_matchups["fillNaN_glorys"] = xr.DataArray(
        np.zeros(len(time_matchups), dtype=int),
        dims=["AS_TIME"],
    )

    # Empty-time checks to avoid index errors downstream
    if len(time_matchups) == 0 or len(time_wave) == 0 or len(time_glorys) == 0:
        log(
            "Empty time array in sat-buoy matchups or wave or GLORYS data",
            level="ERR",
            location=coord_str,
        )
        return None, None

    wave_indices = []
    glorys_indices = []

    wave_indx = 0
    glorys_indx = 0

    # Loop over each AS matchup time, advancing wave/GLORYS indices as needed
    for i in range(len(time_matchups)):
        # --- Wave matching ---
        diff_wave = (time_wave[wave_indx] - time_matchups[i]).astype(
            "timedelta64[s]"
        ).astype(int)
        # Advance wave index while it's too far in the past
        while diff_wave <= -(tolerance_wave_insecs / 2) and (
            wave_indx < len(time_wave) - 1
        ):
            wave_indx += 1
            diff_wave = (time_wave[wave_indx] - time_matchups[i]).astype(
                "timedelta64[s]"
            ).astype(int)

        wave_indices.append(wave_indx)
        # Mark if the final candidate is too far in the future
        if diff_wave > tolerance_wave_insecs / 2:
            ds_matchups["fillNaN_wave"].values[i] = 1
        else:
            ds_matchups["fillNaN_wave"].values[i] = 0

        # --- GLORYS matching ---
        diff_glorys = (time_glorys[glorys_indx] - time_matchups[i]).astype(
            "timedelta64[s]"
        ).astype(int)
        # Advance GLORYS index while it's too far in the past
        while diff_glorys <= -(tolerance_glorys_insecs / 2) and (
            glorys_indx < len(time_glorys) - 1
        ):
            glorys_indx += 1
            diff_glorys = (time_glorys[glorys_indx] - time_matchups[i]).astype(
                "timedelta64[s]"
            ).astype(int)

        glorys_indices.append(glorys_indx)
        # Mark if the final candidate is too far in the future
        if diff_glorys > tolerance_glorys_insecs / 2:
            ds_matchups["fillNaN_glorys"].values[i] = 1
        else:
            ds_matchups["fillNaN_glorys"].values[i] = 0

    # Basic diagnostics on number of matches vs missing points
    if not wave_indices:
        log("No time matches found for wave", level="WARN", location=coord_str)
        return None, None
    else:
        log(
            f"{len(wave_indices)} matches found for wave for {len(time_matchups)} points",
            level="INFO",
            location=coord_str,
        )
        log(
            f"{np.sum(ds_matchups['fillNaN_wave'].to_numpy())} wave NaN points",
            level="INFO",
            location=coord_str,
        )

    if not glorys_indices:
        log("No time matches found for GLORYS data", level="WARN", location=coord_str)
        return None, None
    else:
        log(
            f"{len(glorys_indices)} matches found for GLORYS for {len(time_matchups)} points",
            level="INFO",
            location=coord_str,
        )
        log(
            f"{np.sum(ds_matchups['fillNaN_glorys'].to_numpy())} GLORYS NaN points",
            level="INFO",
            location=coord_str,
        )

    # Subselect matched samples in native GLORYS/WAVE time
    ds_glorys_sel = ds_glorys.isel(GLORYS_TIME=glorys_indices)
    ds_wave_sel = ds_wave.isel(WAVE_TIME=wave_indices)

    # Store original times before remapping onto AS_TIME dimension
    WAVE_TIME = ds_wave_sel["WAVE_TIME"].to_numpy()
    GLORYS_TIME = ds_glorys_sel["GLORYS_TIME"].to_numpy()

    # Drop original time variables and rename their dims to AS_TIME
    ds_wave_sel = ds_wave_sel.drop_vars("WAVE_TIME")
    ds_wave_sel = ds_wave_sel.rename_dims({"WAVE_TIME": "AS_TIME"})

    ds_glorys_sel = ds_glorys_sel.drop_vars("GLORYS_TIME")
    ds_glorys_sel = ds_glorys_sel.rename_dims({"GLORYS_TIME": "AS_TIME"})

    # Reattach time variables aligned with AS_TIME
    ds_wave_sel["WAVE_TIME"] = xr.DataArray(WAVE_TIME, dims=["AS_TIME"])
    ds_glorys_sel["GLORYS_TIME"] = xr.DataArray(GLORYS_TIME, dims=["AS_TIME"])

    return ds_wave_sel, ds_glorys_sel


# ============== MAIN PROCESSING ==================
def process_matchup(lat, lon):
    """
    Pipeline for a single TAO location:

    1. Build filenames for AS–TAO matchup, wave, GLORYS, and output.
    2. If output exists and is valid, skip.
    3. If any inputs are missing, skip with a warning.
    4. Load and sort datasets by time.
    5. Convert time coordinates to datetime64[ns].
    6. Match wave and GLORYS times onto AS_TIME.
    7. Merge all datasets and write a single NetCDF for this location.
    """
    coord_str = format_coord(lat, lon)

    buoySatMatchup_file = (
        BUOY_AS_MATCH_DIR / f"T_{coord_str}_{BUOY_AS_MATCH_FORMAT}.nc"
    )
    wave_file = WAVE_DIR / f"T_{coord_str}_{WAVE_FORMAT}.nc"
    glorys_file = GLORYS_DIR / f"T_{coord_str}_{GLORYS_FORMAT}.nc"
    out_file = OUT_DIR / f"T_{coord_str}_{OUT_FORMAT}.nc"

    # If output exists, test if it's a valid NetCDF; otherwise delete and regenerate.
    if out_file.exists():
        try:
            with xr.open_dataset(out_file, engine="h5netcdf") as ds:
                ds.load()
            log(f"{out_file} already exists and is valid, skipping.", level="INFO")
            return
        except Exception as e:
            log(
                f"{out_file} is corrupt or unreadable. Deleting and regenerating. Error: {e}",
                level="WARN",
            )
            out_file.unlink()

    # Basic existence checks for required inputs
    if not buoySatMatchup_file.exists():
        log(f"Missing matchup file: {buoySatMatchup_file}", level="WARN", location=coord_str)
        return
    if not wave_file.exists():
        log(f"Missing wave file: {wave_file}", level="WARN", location=coord_str)
        return
    if not glorys_file.exists():
        log(f"Missing GLORYS file: {glorys_file}", level="WARN", location=coord_str)
        return

    log("Processing", level="INFO", location=coord_str)

    try:
        # Open input datasets for this location
        ds_matchup = xr.open_dataset(buoySatMatchup_file)
        ds_wave = xr.open_dataset(wave_file)
        ds_glorys = xr.open_dataset(glorys_file)

        # Sort by time to satisfy assumptions of the matching algorithm
        ds_matchup = ds_matchup.sortby("AS_TIME")
        ds_wave = ds_wave.sortby("time")
        ds_glorys = ds_glorys.sortby("time")

        # Normalize time variables to datetime64[ns]
        ds_matchup = convert_to_datetime(ds_matchup, "AS_TIME")
        ds_wave = convert_to_datetime(ds_wave, "time")
        ds_glorys = convert_to_datetime(ds_glorys, "time")

        # Align wave and GLORYS with AS_TIME axis
        ds_wave_matched, ds_glorys_matched = match_times(
            ds_matchup,
            ds_wave,
            ds_glorys,
            coord_str=coord_str,
        )
        if ds_wave_matched is None or ds_glorys_matched is None:
            # Matching failed or arrays were empty
            return

        # Merge AS–TAO, wave, and GLORYS into a single Dataset
        merged = xr.merge([ds_matchup, ds_wave_matched, ds_glorys_matched])

        # Save output with unlimited time dimension for potential appends
        merged.to_netcdf(out_file, unlimited_dims="AS_TIME")
        log(f"Saved to {out_file}", level="OK", location=coord_str)

    except Exception as e:
        log(f"Exception during processing: {e}", level="ERR", location=coord_str)


# ============== MAIN =============================
def main():
    """
    High-level driver:

    - Distribute (lat, lon) tasks across MPI ranks.
    - Each rank runs process_matchup on its subset.
    """
    my_tasks = distribute_tasks(TASKS)
    for lat, lon in my_tasks:
        process_matchup(lat, lon)


if __name__ == "__main__":
    main()
