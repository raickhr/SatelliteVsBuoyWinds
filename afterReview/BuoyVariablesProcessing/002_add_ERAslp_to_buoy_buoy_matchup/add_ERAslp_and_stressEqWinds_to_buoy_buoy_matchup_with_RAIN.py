#!/usr/bin/env python3
"""
Compute air density and stress-equivalent 10 m winds for TAO–ERA5
matchups at each TAO location, using ERA5 sea-level pressure (SLP).

For each (lat, lon) TAO position, we expect:

- An input TAO matchup file containing AIRT, RELH, WSPD_10N, etc.:

    ROOT_DIR / "Buoy/TAO_data/extracted/10NWINDS_WIND_AIRT_SST_RH" /
        "T_{coord_str}_10NWINDS_WIND_AIRT_SST_RH.nc"

- An ERA5 reanalysis file with hourly sp (surface pressure) and
  other fields:

    ROOT_DIR / "ERA5_reanalysis_data" /
        "T_{coord_str}_concatenated_1999-2020_ERA5_hourly_u10_v10_t2m_d2m_sp.nc"

This script:
    * Interpolates ERA5 SLP ('sp') in time to the matchup TIME axis
      (quadratic in time).
    * Computes air density and stress-equivalent winds (WSPD_10S).
    * Writes one output NetCDF per TAO location to:

        ROOT_DIR / "ERAslp_density_stressEqWnd" /
            "T_{coord_str}_ERAslp_density_stressEqWnd.nc"
"""

import os
from pathlib import Path

import numpy as np
import xarray as xr
from mpi4py import MPI

from utils import (
    log,
    convert_to_datetime,
    format_coord,
    interpolate_era5slp_to_matchups,
    calculate_density_stressEqWinds,
)

# ============== CONFIGURATION =====================
LAT_LIST = [-9, -8, -5, -2, 0, 2, 5, 8, 9]
LON_LIST = [-95, -110, -125, -140, -155, -170, -180, 165]
TASKS = [(lat, lon) for lat in LAT_LIST for lon in LON_LIST]

ROOT_DIR = Path(
    "/srv/data2/srai_poseidon/srai_poseidon/observation/SatelliteVsBuoy/downloads"
)

# TAO co-located RH, AIRT, WSPD, WDIR matchup files
MATCH_DIR = ROOT_DIR / "Buoy/TAO_data/extracted/RAIN_10NWINDS_WIND_AIRT_SST_RH"
MATCH_FORMAT = "RAIN_10NWINDS_WIND_AIRT_SST_RH"


# ERA5 reanalysis files (one per TAO location)
ERA_DIR = ROOT_DIR / "ERA5_reanalysis_data"
ERA_SUFFIX = "concatenated_1999-2020_ERA5_hourly_u10_v10_t2m_d2m_sp"

# Output directory
OUT_DIR = ROOT_DIR / "ERAslp_density_RAIN_stressEqWnd"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_FORMAT = "ERAslp_density_RAIN_stressEqWnd"

# ============== MPI SETUP ========================
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()


# ============== HELPERS ==========================
def distribute_tasks(tasks):
    """
    Distribute a flat list of tasks evenly across MPI ranks.

    Parameters
    ----------
    tasks : list
        List of arbitrary task descriptors (e.g. (lat, lon) tuples).

    Returns
    -------
    list
        Sublist of tasks belonging to the current MPI rank.
    """
    n = len(tasks)
    if n == 0:
        return []

    avg, rem = divmod(n, size)
    counts = [avg + 1 if r < rem else avg for r in range(size)]
    starts = [sum(counts[:r]) for r in range(size)]
    ends = [start + count for start, count in zip(starts, counts)]
    return tasks[starts[rank]:ends[rank]]


# ============== MAIN PROCESSING ==================
def process_matchup(lat, lon):
    """
    Pipeline for a single TAO location:

    1. Build filenames for the TAO matchup file and
       the ERA5 time series file containing hourly SLP.
    2. If output exists and is valid, skip.
    3. If any inputs are missing, skip with a warning.
    4. Load and sort datasets by time.
    5. Convert time coordinates to datetime64[ns].
    6. Interpolate ERA5 SLP in time to the TIME axis using quadratic
       interpolation.
    7. Compute air density and stress-equivalent winds.
    8. Save the augmented matchup dataset to a new NetCDF file.
    """
    coord_str = format_coord(lat, lon)

    matchup_file = MATCH_DIR / f"T_{coord_str}_{MATCH_FORMAT}.nc"
    era5_file = ERA_DIR / f"T_{coord_str}_{ERA_SUFFIX}.nc"
    out_file = OUT_DIR / f"T_{coord_str}_{OUT_FORMAT}.nc"

    # If output exists, test if it's a valid NetCDF; otherwise delete and regenerate.
    if out_file.exists():
        try:
            with xr.open_dataset(out_file, engine="h5netcdf") as ds_test:
                ds_test.load()
            log(f"{out_file} already exists and is valid, skipping.", level="INFO",
                location=coord_str)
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

        # Sort by time
        if "TIME" in ds_matchup:
            ds_matchup = ds_matchup.sortby("TIME")
        if "time" in ds_era5:
            ds_era5 = ds_era5.sortby("time")

        # Normalize time variables to datetime64[ns]
        ds_matchup = convert_to_datetime(ds_matchup, "TIME")
        ds_era5 = convert_to_datetime(ds_era5, "time")

        # Interpolate ERA5 SLP to TIME axis
        ds_matchup = interpolate_era5slp_to_matchups(
            ds_matchup,
            ds_era5,
            coord_str=coord_str,
        )

        # Compute air density and stress-equivalent winds
        ds_matchup = calculate_density_stressEqWinds(ds_matchup)

        # Save output with unlimited time dimension for potential appends
        ds_matchup.to_netcdf(out_file, unlimited_dims="TIME")
        log(f"Saved to {out_file}", level="OK", location=coord_str)

    except Exception as e:
        log(f"Exception during processing: {e}", level="ERR", location=coord_str)
    finally:
        # Be nice and close datasets
        try:
            ds_matchup.close()
        except Exception:
            pass
        try:
            ds_era5.close()
        except Exception:
            pass


# ============== MAIN =============================
def main():
    """
    High-level driver:

    - Distribute (lat, lon) tasks across MPI ranks.
    - Each rank runs process_matchup on its subset.
    """
    my_tasks = distribute_tasks(TASKS)
    log(f"Assigned {len(my_tasks)} task(s).", level="INFO")
    for lat, lon in my_tasks:
        process_matchup(lat, lon)


if __name__ == "__main__":
    main()
