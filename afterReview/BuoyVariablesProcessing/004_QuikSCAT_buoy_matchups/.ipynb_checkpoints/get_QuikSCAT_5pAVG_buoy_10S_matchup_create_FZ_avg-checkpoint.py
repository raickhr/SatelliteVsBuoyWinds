#!/usr/bin/env python3
"""
Collocate QuikSCAT and TAO buoy time series at fixed locations using MPI.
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
QS_IN_DIR = ROOT_DIR / "QuikSCAT_data/FIVE_POINT_AVG/BUOY_LOC_TSERIES_5ptAVG"
QS_IN_FORMAT = "QS"

BUOY_IN_DIR = ROOT_DIR / "10SWINDS_10NWINDS_WIND_AIRT_SST_RH_2HR_MEAN_VAR"
BUOY_IN_FORMAT = "ERAslp_density_stressEqWnd_10SWINDS_10NWINDS_WIND_AIRT_SST_RH_2HR_MEAN_VAR"

# Output directory for matched QS–TAO datasets
OUT_DIR = ROOT_DIR / "QuikSCAT_TAO_matchups/QuikSCAT_10SWINDS_WIND_AIRT_SST_RH_2HR_MEAN_VAR"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_FORMAT = "QuikSCAT_5pAVG_FZ_AVG_10SWINDS_WIND_AIRT_SST_RH_2hrMeanStdDev"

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

def get_frozen_velocity(
    ds_tao,
    sel_time_indices,
    time_tol=np.timedelta64(610, "s"),# sampling is 10 minutes , i am putting 10 secs tol, because sometimes it is not exactly 10min.
    sample_dt_seconds=600, 
    target_distance_km=25.0,
):
    """
    Compute frozen-field averaged 10-m neutral and stress-equivalent winds
    around selected TAO times using symmetric temporal expansion until the
    estimated advective distance reaches target_distance_km.

    Notes
    -----
    This version preserves the original logic:
    - success is based on continuity, not necessarily on reaching target_distance_km
    - displacement is based on net vector displacement, not cumulative path length
    """
    ds_tao = ds_tao.copy()

    time_arr = ds_tao["TAO_TIME"].to_numpy()
    tlen = len(time_arr)

    sel_time_indices = np.unique(np.asarray(sel_time_indices, dtype=np.int64))
    sel_time_indices = sel_time_indices[
        (sel_time_indices >= 0) & (sel_time_indices < tlen)
    ]

    sample_dt = np.timedelta64(sample_dt_seconds, "s")
    max_integration_time = np.timedelta64(12*3600, "s")
    dt_km_factor = sample_dt_seconds / 1000.0

    # Pull required variables into NumPy once
    uwnd_4m = ds_tao["UWND"].sel(HEIGHT=4.0, method="nearest").to_numpy()
    vwnd_4m = ds_tao["VWND"].sel(HEIGHT=4.0, method="nearest").to_numpy()

    uwnd_10s = ds_tao["UWND_10S"].to_numpy()
    vwnd_10s = ds_tao["VWND_10S"].to_numpy()

    u10n_x = ds_tao["U10N_x"].sel(HEIGHT=10, method="nearest").to_numpy()
    u10n_y = ds_tao["U10N_y"].sel(HEIGHT=10, method="nearest").to_numpy()

    # Preallocate output arrays
    avg_uwnd_10n = np.full(tlen, np.nan, dtype=np.float64)
    avg_vwnd_10n = np.full(tlen, np.nan, dtype=np.float64)
    avg_wspd_10n = np.full(tlen, np.nan, dtype=np.float64)

    avg_uwnd_10s = np.full(tlen, np.nan, dtype=np.float64)
    avg_vwnd_10s = np.full(tlen, np.nan, dtype=np.float64)
    avg_wspd_10s = np.full(tlen, np.nan, dtype=np.float64)

    integration_time_arr = np.full(
        tlen, np.timedelta64("NaT"), dtype="timedelta64[s]"
    )

    for time_index in sel_time_indices:
        uvel = uwnd_4m[time_index]
        vvel = vwnd_4m[time_index]

        x_disp = uvel * dt_km_factor
        y_disp = vvel * dt_km_factor
        total_disp = np.hypot(x_disp, y_disp)

        is_contiguous = True
        integration_time = sample_dt

        left_index = time_index
        right_index = time_index

        while (
            total_disp < target_distance_km
            and is_contiguous
            and integration_time < max_integration_time
        ):
            left_candidate = left_index - 1
            right_candidate = right_index + 1

            if left_candidate < 0 or right_candidate >= tlen:
                is_contiguous = False
                break

            dt_left = abs(time_arr[left_candidate + 1] - time_arr[left_candidate])
            dt_right = abs(time_arr[right_candidate] - time_arr[right_candidate - 1])

            if dt_left > time_tol or dt_right > time_tol:
                # print(dt_left/1e9, dt_right/1e9)
                # print(time_arr[left_candidate:right_candidate+1])
                is_contiguous = False
                break

            left_index = left_candidate
            right_index = right_candidate

            x_disp = np.sum(uwnd_4m[left_index:right_index + 1]) * dt_km_factor
            y_disp = np.sum(vwnd_4m[left_index:right_index + 1]) * dt_km_factor
            total_disp = np.hypot(x_disp, y_disp)

            integration_time = (right_index - left_index + 1) * sample_dt

        if is_contiguous:
            avg_uwnd_10n[time_index] = np.mean(u10n_x[left_index:right_index + 1])
            avg_vwnd_10n[time_index] = np.mean(u10n_y[left_index:right_index + 1])
            avg_wspd_10n[time_index] = np.hypot(
                avg_uwnd_10n[time_index], avg_vwnd_10n[time_index]
            )

            avg_uwnd_10s[time_index] = np.mean(uwnd_10s[left_index:right_index + 1])
            avg_vwnd_10s[time_index] = np.mean(vwnd_10s[left_index:right_index + 1])
            avg_wspd_10s[time_index] = np.hypot(
                avg_uwnd_10s[time_index], avg_vwnd_10s[time_index]
            )

            integration_time_arr[time_index] = integration_time

    coords = {"TAO_TIME": ds_tao["TAO_TIME"]}

    ds_tao["avg_UWND_10N"] = xr.DataArray(
        avg_uwnd_10n, dims=("TAO_TIME",), coords=coords
    )
    ds_tao["avg_VWND_10N"] = xr.DataArray(
        avg_vwnd_10n, dims=("TAO_TIME",), coords=coords
    )
    ds_tao["avg_WSPD_10N"] = xr.DataArray(
        avg_wspd_10n, dims=("TAO_TIME",), coords=coords
    )

    ds_tao["avg_UWND_10S"] = xr.DataArray(
        avg_uwnd_10s, dims=("TAO_TIME",), coords=coords
    )
    ds_tao["avg_VWND_10S"] = xr.DataArray(
        avg_vwnd_10s, dims=("TAO_TIME",), coords=coords
    )
    ds_tao["avg_WSPD_10S"] = xr.DataArray(
        avg_wspd_10s, dims=("TAO_TIME",), coords=coords
    )

    ds_tao["integration_time_frozen_field"] = xr.DataArray(
        integration_time_arr, dims=("TAO_TIME",), coords=coords
    )

    return ds_tao

def select_matching_time(
    ds_qs,
    ds_tao,
    loc_string,
    time_qs="TIME",
    time_tao="TIME",
    tolerance_seconds=600,
):
    """
    Match QS and TAO time series using a two-pointer walk, accepting
    pairs within ±tolerance_seconds.
    """

    # Work on sorted copies to ensure monotonic time
    ds_qs = ds_qs.copy().sortby(time_qs)
    ds_tao = ds_tao.copy().sortby(time_tao)

    # Rename time coordinates to avoid confusion during merge
    ds_qs = ds_qs.rename({time_qs: "QS_TIME"})
    ds_tao = ds_tao.rename({time_tao: "TAO_TIME"})

    # Remove redundant spatial coordinates from TAO (prevents merge conflicts)
    for coord in ("LATITUDE", "LONGITUDE"):
        if coord in ds_tao:
            ds_tao = ds_tao.drop_vars(coord)

    # Extract time arrays
    t_qs = ds_qs["QS_TIME"].values
    t_tao = ds_tao["TAO_TIME"].values

    # Sanity check
    if len(t_qs) == 0 or len(t_tao) == 0:
        raise ValueError(
            f"No time points in QS ({len(t_qs)}) or TAO ({len(t_tao)}) "
            f"for {loc_string}"
        )

    tol = np.timedelta64(tolerance_seconds, "s")

    # Two-pointer walk through both time arrays
    i = j = 0
    matches = []

    while i < len(t_qs) and j < len(t_tao):
        dt = abs(t_qs[i] - t_tao[j])
        if dt <= tol:
            matches.append((i, j))
            i += 1
            j += 1
        elif t_qs[i] < t_tao[j]:
            i += 1
        else:
            j += 1

    # Require at least one successful match
    if not matches:
        raise ValueError(f"No matching times found for {loc_string}")
    

    # Subselect matched indices
    idx = np.array(matches, dtype=int)

    # get avg winds with frozen field approx 
    ds_tao = get_frozen_velocity(ds_tao, idx[:, 1])

    # Subselect matched indices
    qs_sel = ds_qs.isel(QS_TIME=idx[:, 0])
    tao_sel = ds_tao.isel(TAO_TIME=idx[:, 1])

    

    # Preserve original TAO times while aligning dimensions to QS_TIME
    tao_time_orig = tao_sel["TAO_TIME"].values
    tao_sel = tao_sel.rename({"TAO_TIME": "QS_TIME"})
    tao_sel["QS_TIME"] = qs_sel["QS_TIME"]
    tao_sel["TAO_TIME"] = xr.DataArray(tao_time_orig, dims=("QS_TIME",))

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
    #   "n_qs": int or None,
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
        sat_file = QS_IN_DIR / f"{loc_prefix}_{QS_IN_FORMAT}.nc"
        out_file = OUT_DIR / f"{loc_prefix}_{OUT_FORMAT}.nc"

        n_processed += 1

        # Initialize record for this location
        record = {
            "loc_prefix": loc_prefix,
            "status": "unknown",
            "n_qs": None,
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
            record["n_qs"] = ds_sat.sizes.get("time", 0)
            record["n_tao"] = ds_buoy.sizes.get("TIME", 0)

            # Time-collocate QS and TAO datasets
            ds_qs, ds_tao = select_matching_time(
                ds_sat,
                ds_buoy,
                loc_string=loc_prefix,
                time_qs="time",
                time_tao="TIME",
            )

            # Number of matched samples
            record["n_match"] = ds_qs.sizes["QS_TIME"]

            # Merge matched datasets and write output
            ds_merged = xr.merge((ds_qs, ds_tao))
            ds_merged.to_netcdf(out_file, unlimited_dims="QS_TIME")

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

        print("\n[GLOBAL SUMMARY] QuikSCAT–TAO matchup by location")
        print(
            "Location         | Status         | N_QS    | N_TAO   | N_match"
        )
        print("-" * 67)

        for rec in flat:
            loc = rec["loc_prefix"]
            status = rec["status"]
            n_qs = rec["n_qs"]
            n_tao = rec["n_tao"]
            n_match = rec["n_match"]

            # Use "-" for None values
            n_qs_str = "-" if n_qs is None else f"{n_qs:7d}"
            n_tao_str = "-" if n_tao is None else f"{n_tao:7d}"
            n_match_str = "-" if n_match is None else f"{n_match:7d}"

            print(
                f"{loc:15s} | {status:13s} | "
                f"{n_qs_str} | {n_tao_str} | {n_match_str}"
            )
        sys.stdout.flush()


if __name__ == "__main__":
    main()
