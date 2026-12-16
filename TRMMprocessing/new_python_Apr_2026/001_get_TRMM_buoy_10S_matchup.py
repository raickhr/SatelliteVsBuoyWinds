#!/usr/bin/env python3
"""
Collocate TRMM and TAO buoy time series at fixed locations using MPI.
"""

import sys
from pathlib import Path

import numpy as np
import xarray as xr
from mpi4py import MPI

# ---------------------------------------------------------------------
# Local utilities
# ---------------------------------------------------------------------
# Add local utils directory to path and import TAO helpers
sys.path.append("../utils")
from TAO_utils import get_fileName_prefix, converttoDatetimeList  # noqa: E402

# ---------------------------------------------------------------------
# MPI setup
# ---------------------------------------------------------------------
# Initialize MPI communicator and get rank information
comm = MPI.COMM_WORLD
NPROCS = comm.Get_size()
RANK = comm.Get_rank()

# ---------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------
# Root directory for all input/output data
ROOT_DIR = (
    Path("/srv/data2/srai_poseidon/srai_poseidon/observation/SatelliteVsBuoy")
    / "downloads"
).resolve()

# Input directories and filename formats
TRMM_IN_DIR = ROOT_DIR / "TRMM_data/TRMM_byTAOpos/renamed"
TRMM_IN_FORMAT = "TRMM"

BUOY_IN_DIR = ROOT_DIR / "10SWINDS_10NWINDS_WIND_AIRT_SST_RH_2HR_MEAN_VAR"
BUOY_IN_FORMAT = "ERAslp_density_stressEqWnd_10SWINDS_10NWINDS_WIND_AIRT_SST_RH_2HR_MEAN_VAR"

# Output directory for matched QS–TAO datasets
OUT_DIR = ROOT_DIR / "TRMM_TAO_matchups/TRMM_10SWINDS_WIND_AIRT_SST_RH_2HR_MEAN_VAR"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_FORMAT = "TRMM_10SWINDS_WIND_AIRT_SST_RH_2hrMeanStdDev"

# Fixed TAO buoy locations to process
LAT_LIST = [-9, -8, -5, -2, 0, 2, 5, 8, 9]
LON_LIST = [-95, -110, -125, -140, -155, -170, -180, 165]


# ---------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------
def divide_tasks(lat_list, lon_list, size, rank):
    """
    Split the full list of (lat, lon) locations evenly across MPI ranks.
    """
    if rank == 0:
        print(f"[INFO] Running with {size} MPI processes")
        sys.stdout.flush()

    # Build full task list and split contiguously across ranks
    task_list = np.array(
        [[lat, lon] for lat in lat_list for lon in lon_list],
        dtype=float,
    )
    return np.array_split(task_list, size)[rank]


def select_matching_time(
    ds_trmm,
    ds_tao,
    loc_string,
    time_trmm="time",
    time_tao="TIME",
    tolerance_seconds=600,
):
    """
    Match QS and TAO time series using a two-pointer walk, accepting
    pairs within ±tolerance_seconds.
    """

    # Work on sorted copies to ensure monotonic time
    ds_trmm = ds_trmm.copy().sortby(time_trmm)
    ds_tao = ds_tao.copy().sortby(time_tao)

    # Rename time coordinates to avoid confusion during merge
    ds_trmm = ds_trmm.rename({time_trmm: "TRMM_TIME"})
    ds_tao = ds_tao.rename({time_tao: "TAO_TIME"})

    # Remove redundant spatial coordinates from TAO (prevents merge conflicts)
    for coord in ("LATITUDE", "LONGITUDE"):
        if coord in ds_tao:
            ds_tao = ds_tao.drop_vars(coord)

    # Extract time arrays
    t_trmm = ds_trmm["TRMM_TIME"].values
    t_tao = ds_tao["TAO_TIME"].values

    # Sanity check
    if len(t_trmm) == 0 or len(t_tao) == 0:
        raise ValueError(
            f"No time points in QS ({len(t_trmm)}) or TAO ({len(t_tao)}) "
            f"for {loc_string}"
        )

    tol = np.timedelta64(tolerance_seconds, "s")

    # Two-pointer walk through both time arrays
    i = j = 0
    matches = []

    while i < len(t_trmm) and j < len(t_tao):
        dt = abs(t_trmm[i] - t_tao[j])
        if dt <= tol:
            matches.append((i, j))
            i += 1
            j += 1
        elif t_trmm[i] < t_tao[j]:
            i += 1
        else:
            j += 1

    # Require at least one successful match
    if not matches:
        raise ValueError(f"No matching times found for {loc_string}")

    # Subselect matched indices
    idx = np.array(matches, dtype=int)
    qs_sel = ds_trmm.isel(TRMM_TIME=idx[:, 0])
    tao_sel = ds_tao.isel(TAO_TIME=idx[:, 1])

    # Preserve original TAO times while aligning dimensions to TRMM_TIME
    tao_time_orig = tao_sel["TAO_TIME"].values
    tao_sel = tao_sel.rename({"TAO_TIME": "TRMM_TIME"})
    tao_sel["TRMM_TIME"] = qs_sel["TRMM_TIME"]
    tao_sel["TAO_TIME"] = xr.DataArray(tao_time_orig, dims=("TRMM_TIME",))

    return qs_sel, tao_sel


# ---------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------
def main():
    # Get list of locations assigned to this MPI rank
    tasks_mine = divide_tasks(LAT_LIST, LON_LIST, NPROCS, RANK)

    # Per-rank bookkeeping counters
    n_processed = 0
    n_completed = 0
    n_skipped = 0
    n_failed = 0

    # Per-rank per-location detailed summary
    # Each entry is a dict:
    # {
    #   "loc_prefix": str,
    #   "status": "completed" | "missing_input" | "already_done" | "failed",
    #   "n_trmm": int or None,
    #   "n_tao": int or None,
    #   "n_match": int or None,
    # }
    location_summary = []

    print(f"[INFO] Rank {RANK}: starting with {len(tasks_mine)} locations")
    sys.stdout.flush()

    # Loop over assigned (lat, lon) locations
    for lat, lon in tasks_mine:
        loc_prefix = get_fileName_prefix(lon, lat)

        buoy_file = BUOY_IN_DIR / f"{loc_prefix}_{BUOY_IN_FORMAT}.nc"
        sat_file = TRMM_IN_DIR / f"{loc_prefix}_{TRMM_IN_FORMAT}.nc"
        out_file = OUT_DIR / f"{loc_prefix}_{OUT_FORMAT}.nc"

        n_processed += 1

        # Initialize record for this location
        record = {
            "loc_prefix": loc_prefix,
            "status": "unknown",
            "n_trmm": None,
            "n_tao": None,
            "n_match": None,
        }

        # Skip if either input file is missing
        if not buoy_file.is_file() or not sat_file.is_file():
            record["status"] = "missing_input"
            location_summary.append(record)

            print(f"[WARN] Rank {RANK}: missing input for {loc_prefix}")
            sys.stdout.flush()
            n_skipped += 1
            continue

        # Skip if output already exists (safe for re-runs)
        if out_file.is_file():
            record["status"] = "already_done"
            location_summary.append(record)

            # No need to be too chatty here, but keep a brief note
            print(f"[INFO] Rank {RANK}: already done {loc_prefix}")
            sys.stdout.flush()
            n_skipped += 1
            continue

        try:
            # Load datasets
            ds_buoy = xr.open_dataset(buoy_file)
            ds_sat = xr.open_dataset(sat_file)

            # Normalize time coordinates to Python datetime objects
            ds_buoy = converttoDatetimeList(ds_buoy, timeVar="TIME")
            ds_sat = converttoDatetimeList(ds_sat, timeVar="time")

            # Record original counts before matching
            record["n_trmm"] = ds_sat.sizes.get("time", 0)
            record["n_tao"] = ds_buoy.sizes.get("TIME", 0)

            # Time-collocate QS and TAO datasets
            ds_trmm, ds_tao = select_matching_time(
                ds_sat,
                ds_buoy,
                loc_string=loc_prefix,
                time_trmm="time",
                time_tao="TIME",
            )

            # Number of matched samples
            record["n_match"] = ds_trmm.sizes["TRMM_TIME"]

            # Merge matched datasets and write output
            ds_merged = xr.merge((ds_trmm, ds_tao))
            ds_merged.to_netcdf(out_file, unlimited_dims="TRMM_TIME")

            # Explicitly close files
            ds_buoy.close()
            ds_sat.close()
            ds_merged.close()

            record["status"] = "completed"
            n_completed += 1

        except Exception as e:
            # Catch per-location failures without killing the MPI job
            record["status"] = "failed"
            print(
                f"[ERROR] Rank {RANK}: failed at {loc_prefix}\n{repr(e)}"
            )
            sys.stdout.flush()
            n_failed += 1

        # Append record for this location (completed or failed)
        location_summary.append(record)

    # Per-rank quick summary
    print(
        f"[SUMMARY] Rank {RANK}: "
        f"processed={n_processed}, "
        f"completed={n_completed}, "
        f"skipped={n_skipped}, "
        f"failed={n_failed}"
    )
    sys.stdout.flush()

    # Synchronize ranks before final global summary
    comm.Barrier()

    # Gather per-rank location summaries to rank 0
    all_summaries = comm.gather(location_summary, root=0)

    if RANK == 0:
        # Flatten list-of-lists into a single list of records
        flat = [rec for sublist in all_summaries for rec in sublist]

        # Sort by location prefix for readability
        flat.sort(key=lambda r: r["loc_prefix"])

        print("\n[GLOBAL SUMMARY] TRMM–TAO matchup by location")
        print(
            "Location         | Status         | N_TRMM    | N_TAO   | N_match"
        )
        print("-" * 67)

        for rec in flat:
            loc = rec["loc_prefix"]
            status = rec["status"]
            n_trmm = rec["n_trmm"]
            n_tao = rec["n_tao"]
            n_match = rec["n_match"]

            # Use "-" for None values
            n_trmm_str = "-" if n_trmm is None else f"{n_trmm:7d}"
            n_tao_str = "-" if n_tao is None else f"{n_tao:7d}"
            n_match_str = "-" if n_match is None else f"{n_match:7d}"

            print(
                f"{loc:15s} | {status:13s} | "
                f"{n_trmm_str} | {n_tao_str} | {n_match_str}"
            )
        sys.stdout.flush()


if __name__ == "__main__":
    main()
