import sys
import os
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.interpolate import interp1d
from mpi4py import MPI

# ============== CONFIGURATION =====================
# Define fixed TAO buoy locations and build a flat task list (one per lat/lon).
LAT_LIST = [-9, -8, -5, -2, 0, 2, 5, 8, 9]
LON_LIST = [-95, -110, -125, -140, -155, -170, -180, 165]
TASKS = [(lat, lon) for lat in LAT_LIST for lon in LON_LIST]

# Root data directory
ROOT_DIR = Path(
    "/srv/data2/srai_poseidon/srai_poseidon/observation/SatelliteVsBuoy/downloads"
)

# ASCAT–TAO–ERA5–wave matchup files (already produced by a previous script)
# These already contain AS_TIME, ASCAT, TAO, wave, and possibly other ERA5 vars.
METOP_DIR = "MetOP_B"
MATCH_DIR = ROOT_DIR / f"ASCAT_TAO_GLORYS_WAVE_matchups/{METOP_DIR}"
MATCH_FORMAT = "ASCAT_GLORYS_WAVE_10NWINDS_WIND_AIRT_SST_RH_2hrMeanStdDev"

# ERA5 reanalysis files (one per TAO location), containing hourly SLP (sp)
ERA_DIR = ROOT_DIR / "ERA5_reanalysis_data"
# Template suffix for ERA5 time series files, e.g.:
#   T_09S_180W_concatenated_1999-2020_ERA5_hourly_u10_v10_t2m_d2m_sp.nc
ERA_SUFFIX = "concatenated_1999-2020_ERA5_hourly_u10_v10_t2m_d2m_sp"

# Output directory for matchup files augmented with ERA5 SLP interpolation
OUT_DIR = ROOT_DIR / f"ERAslp_ASCAT_TAO_GLORYS_WAVE_matchups/{METOP_DIR}"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_FORMAT = "ERAslp_ASCAT_GLORYS_WAVE_10NWINDS_WIND_AIRT_SST_RH_2hrMeanStdDev"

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

    Returns
    -------
    list
        Sublist of tasks belonging to the current rank.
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

    Parameters
    ----------
    ds : xr.Dataset
        Input dataset.
    time_var : str, optional
        Name of the time coordinate/variable to convert (default 'TIME').

    Returns
    -------
    xr.Dataset
        Dataset with `time_var` converted to datetime64[ns].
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


def interpolate_era5slp_to_matchups(
    ds_matchups,
    ds_era5,
    coord_str,
    era5_time_var="time",
    era5_lat_var="latitude",
    era5_lon_var="longitude",
):
    """
    Interpolate ERA5 sea-level pressure (SLP) in time to AS_TIME in a
    ASCAT–TAO matchup dataset, using 2nd-order (quadratic) interpolation.

    The ERA5 SLP field is assumed to be hourly and defined on a regular
    time axis, while the matchup times AS_TIME are irregular. This
    function:

    1. Renames ERA5 time/lat/lon coordinates to standard names
       ('ERA5_TIME', 'ERA5_LAT', 'ERA5_LON').
    2. Extracts the SLP time series at a single ERA5 grid point
       (here, index [0, 0] in lat/lon).
    3. Converts both ERA5 times and AS_TIME to seconds since epoch.
    4. Builds a 1D quadratic interpolant in time with SciPy's interp1d.
    5. Evaluates the interpolant at all AS_TIME points.
    6. Attaches the interpolated SLP as 'ERA5_SLP_interp' on ds_matchups.

    Parameters
    ----------
    ds_matchups : xr.Dataset
        Dataset containing the matchup time coordinate 'AS_TIME'.
    ds_era5 : xr.Dataset
        ERA5 dataset with fields including 'sp' (surface pressure) and
        a time coordinate (default 'time').
    coord_str : str
        Location string used for logging (e.g., '09S_095W').
    era5_time_var : str, optional
        Name of the ERA5 time coordinate in ds_era5 (default 'time').
    era5_lat_var : str, optional
        Name of the ERA5 latitude coordinate (default 'latitude').
    era5_lon_var : str, optional
        Name of the ERA5 longitude coordinate (default 'longitude').

    Returns
    -------
    xr.Dataset
        The input ds_matchups, augmented with a new variable
        'ERA5_SLP_interp' defined on AS_TIME.
    """

    # Standardize coordinate names for ERA5
    ds_era5 = ds_era5.rename(
        {
            era5_time_var: "ERA5_TIME",
            era5_lat_var: "ERA5_LAT",
            era5_lon_var: "ERA5_LON",
        }
    )

    # Extract base time arrays
    time_matchups = ds_matchups["AS_TIME"].to_numpy()
    time_era5 = ds_era5["ERA5_TIME"].to_numpy()

    if len(time_era5) == 0 or len(time_matchups) == 0:
        log(
            "Empty time array in matchups or ERA5; skipping interpolation.",
            level="WARN",
            location=coord_str,
        )
        return ds_matchups

    # Convert times to seconds since epoch for interp1d
    epoch = np.datetime64("1970-01-01T00:00:00")

    t_era5_sec = (time_era5 - epoch) / np.timedelta64(1, "s")
    t_match_sec = (time_matchups - epoch) / np.timedelta64(1, "s")

    # ------------------------------------------------------------------
    # Build quadratic interpolant for SLP at a single ERA5 grid point
    # ------------------------------------------------------------------
    # NOTE: here we use the first grid point [0, 0]; adjust isel(...) as
    # needed if you want a different location or nearest-neighbor in space.
    era5_slp = ds_era5["sp"].isel(ERA5_LAT=0, ERA5_LON=0).values

    # Sanity check: time dimension must match ERA5_TIME length
    if era5_slp.shape[0] != t_era5_sec.shape[0]:
        raise ValueError(
            f"ERA5 SLP time dimension ({era5_slp.shape[0]}) does not "
            f"match ERA5_TIME length ({t_era5_sec.shape[0]}) at {coord_str}."
        )

    slp_interp_fun = interp1d(
        t_era5_sec,
        era5_slp,
        kind="quadratic",        # 2nd order in time
        bounds_error=False,      # no exception outside range
        fill_value=np.nan,       # NaN outside ERA5 time range
    )

    # Evaluate at matchup times
    era5_slp_match = slp_interp_fun(t_match_sec)  # 1D array, same length as AS_TIME

    # Attach as an xarray DataArray aligned with AS_TIME
    era5_slp_da = xr.DataArray(
        era5_slp_match,
        dims=["AS_TIME"],
        coords={"AS_TIME": ds_matchups["AS_TIME"]},
        name="ERA5_SLP_interp",
        attrs={
            "long_name": "ERA5 sea-level pressure, quadratic interpolation to AS_TIME",
            "units": "Pa",
        },
    )

    ds_matchups["ERA5_SLP_interp"] = era5_slp_da

    return ds_matchups


# ============== MAIN PROCESSING ==================
def process_matchup(lat, lon):
    """
    Pipeline for a single TAO location:

    1. Build filenames for the existing AS–TAO–ERA5–wave matchup file and
       the ERA5 time series file containing hourly SLP.
    2. If output exists and is valid, skip.
    3. If any inputs are missing, skip with a warning.
    4. Load and sort datasets by time.
    5. Convert time coordinates to datetime64[ns].
    6. Interpolate ERA5 SLP in time to the AS_TIME axis using quadratic
       interpolation.
    7. Save the augmented matchup dataset to a new NetCDF file.
    """
    coord_str = format_coord(lat, lon)

    # Input matchup file (AS–TAO–ERA5–wave, already collocated on AS_TIME)
    matchup_file = MATCH_DIR / f"T_{coord_str}_{MATCH_FORMAT}.nc"

    # ERA5 time series file (hourly u10, v10, t2m, d2m, sp for this location)
    era5_file = ERA_DIR / f"T_{coord_str}_{ERA_SUFFIX}.nc"

    # Output file with added ERA SLP interpolation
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
                f"{out_file} is corrupt or unreadable. Deleting and regenerating. "
                f"Error: {e}",
                level="WARN",
                location=coord_str,
            )
            out_file.unlink()

    # Basic existence checks for required inputs
    if not matchup_file.exists():
        log(
            f"Missing matchup file: {matchup_file}",
            level="WARN",
            location=coord_str,
        )
        return
    if not era5_file.exists():
        log(
            f"Missing ERA5 file: {era5_file}",
            level="WARN",
            location=coord_str,
        )
        return

    log("Processing", level="INFO", location=coord_str)

    try:
        # Open input datasets for this location
        ds_matchup = xr.open_dataset(matchup_file)
        ds_era5 = xr.open_dataset(era5_file)

        # Sort by time to satisfy assumptions of interpolation logic
        ds_matchup = ds_matchup.sortby("AS_TIME")
        ds_era5 = ds_era5.sortby("time")

        # Normalize time variables to datetime64[ns]
        ds_matchup = convert_to_datetime(ds_matchup, "AS_TIME")
        ds_era5 = convert_to_datetime(ds_era5, "time")

        # Interpolate ERA5 SLP to AS_TIME axis and attach to ds_matchup
        ds_matchup = interpolate_era5slp_to_matchups(
            ds_matchup,
            ds_era5,
            coord_str=coord_str,
        )

        # Save output with unlimited time dimension for potential appends
        ds_matchup.to_netcdf(out_file, unlimited_dims="AS_TIME")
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
