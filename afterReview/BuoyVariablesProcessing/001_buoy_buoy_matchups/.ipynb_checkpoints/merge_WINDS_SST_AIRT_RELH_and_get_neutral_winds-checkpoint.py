#!/usr/bin/env python3
"""
Compute 10 m neutral winds (WSPD_10N) and 10 m winds (WSPD_10)
from TAO buoy data using COARE 3.5, in parallel with MPI.

For each TAO position (lat, lon), this script:

  * Finds the concatenated TAO files for:
        WIND (with WSPD at HEIGHT=4 m)
        AIRT (air temperature at HEIGHT=3 m)
        SST  (sea surface temperature at DEPTH=1 m)
        RH   (relative humidity at HEIGHT=3 m)
  * Aligns them on their common TIME coordinate using a while-loop
    pointer-matching algorithm.
  * Calls coare35vn() to compute:
        - neutral 10 m wind speed (U10N)
        - 10 m wind speed (U10)
  * Writes an output NetCDF for that position with:
        WSPD_10N[TIME]
        WSPD_10[TIME]
    plus all original aligned variables.

Each MPI rank handles a subset of (lat, lon) pairs and displays its own
tqdm progress bar, with bar positions synchronized relative to the
current terminal cursor row.
"""

import sys
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from datetime import datetime
import glob
import termios
import tty

import numpy as np
import pandas as pd
import xarray as xr
from mpi4py import MPI
from tqdm.auto import tqdm

# COARE 3.5 (assumes ../COARE3p5 is correct relative path)
sys.path.append("../COARE3p5")
from coare35vn import coare35vn  # type: ignore

sys.path.append("../utils")
from TAO_utils import get_fileName_prefix, remove_duplicate_in_time


# ---------------------------------------------------------------------
# MPI setup
# ---------------------------------------------------------------------
comm = MPI.COMM_WORLD
nprocs = comm.Get_size()
rank = comm.Get_rank()


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
ROOT_DIR = (
    Path("/srv/data2/srai_poseidon/srai_poseidon/observation/SatelliteVsBuoy"
         "/downloads/Buoy/TAO_data/extracted")
    .resolve()
)

# Where concatenated TAO buoy files live by variable:
#   ROOT_DIR / "WIND" / prefix / prefix_concatenated_*_WIND.nc
#   ROOT_DIR / "AIRT" / prefix / prefix_concatenated_*_AIRT.nc
#   ROOT_DIR / "SST"  / prefix / prefix_concatenated_*_SST.nc
#   ROOT_DIR / "RH"   / prefix / prefix_concatenated_*_RH.nc
VAR_DIRS = {
    "WIND": ROOT_DIR / "WIND",
    "AIRT": ROOT_DIR / "AIRT",
    "SST":  ROOT_DIR / "SST",
    "RH":   ROOT_DIR / "RH",
}

# Output directory for neutral-wind products
OUT_DIR = ROOT_DIR / "10NWINDS_WIND_AIRT_SST_RH"
OUT_DIR.mkdir(parents=True, exist_ok=True)

#filename format 
SUFFIX ="10NWINDS_WIND_AIRT_SST_RH"


# ---------------------------------------------------------------------
# Terminal helpers for cursor position (rank 0 only)
# ---------------------------------------------------------------------
def get_cursor_row():
    """
    Query the terminal for the current cursor row using ANSI ESC[6n.

    Returns
    -------
    row : int
        0-based row index (approx). If stdin is not a TTY or the query
        fails, returns 0 as a safe default.

    Notes
    -----
    - Only really meaningful on rank 0 and when attached to a real TTY.
    - In an HPC batch job, this usually just returns 0.
    """
    if not sys.stdin.isatty():
        return 0

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        # Put terminal into cbreak mode
        tty.setcbreak(fd)
        # Ask for cursor position
        sys.stdout.write("\033[6n")
        sys.stdout.flush()

        # Response format: ESC [ row ; col R   (e.g. '\x1b[12;34R')
        buf = ""
        while True:
            ch = sys.stdin.read(1)
            if ch == "R":
                buf += ch
                break
            buf += ch

        # buf should now look like '\x1b[12;34R' or '[12;34R'
        buf = buf.lstrip("\x1b")
        if not buf.startswith("["):
            return 0
        buf = buf[1:-1]  # drop '[' and trailing 'R'
        row_str, col_str = buf.split(";")
        row = int(row_str)
        # Return 0-based index so tqdm 'position' stays intuitive
        return max(row - 1, 0)
    except Exception:
        return 0
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


# ---------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------
def convert_to_datetime(ds: xr.Dataset, time_var: str = "TIME") -> xr.Dataset:
    """Ensure TIME is datetime64."""
    ds = ds.assign_coords({time_var: pd.to_datetime(ds[time_var].values)})
    return ds


def divide_tasks(lat_list, lon_list):
    """
    Divide (lat, lon) pairs among MPI ranks using np.array_split.
    Returns a list of (lat, lon) for this rank.
    """
    tasks = [(lat, lon) for lat in lat_list for lon in lon_list]
    chunks = np.array_split(tasks, nprocs)
    return list(map(tuple, chunks[rank]))


def find_concat_file(var: str, prefix: str):
    """
    Find the concatenated TAO file for a given variable and position prefix.

    Expected pattern (under VAR_DIRS[var]/prefix):
        {prefix}_concatenated_*_{var}.nc

    Returns the first match, or None if none found.
    """
    var_dir = VAR_DIRS[var] / prefix
    if not var_dir.is_dir():
        return None

    pattern = var_dir / f"{prefix}_concatenated_*_{var}.nc"
    matches = sorted(glob.glob(str(pattern)))
    if not matches:
        return None
    if len(matches) > 1 and rank == 0:
        print(f"[WARN] Multiple concatenated {var} files for {prefix}, using: {matches[0]}")
        sys.stdout.flush()
    return Path(matches[0])


def select_matching_time(
    ds1: xr.Dataset,
    ds2: xr.Dataset,
    ds3: xr.Dataset,
    ds4: xr.Dataset,
    time_var: str = "TIME",
    desc: str = "",
    base_position: int = 0,
):
    """
    Match time using pointer-based while loop with a per-rank progress bar.
    Assumes TIME is sorted in all datasets.

    Parameters
    ----------
    ds1, ds2, ds3, ds4 : xr.Dataset
        Datasets with a TIME coordinate (sorted ascending).
    time_var : str
        Name of the time coordinate.
    desc : str
        Description for the tqdm bar.
    base_position : int
        Base cursor row offset; the effective bar row for this rank will be
        base_position + rank.

    Returns
    -------
    (ds1_sel, ds2_sel, ds3_sel, ds4_sel) or (None, None, None, None)
        Subsetted datasets with matched TIME indices, or (None,...,None)
        if no matches.
    """
    t1 = ds1[time_var].values
    t2 = ds2[time_var].values
    t3 = ds3[time_var].values
    t4 = ds4[time_var].values

    i = j = k = l = 0
    idx = []

    # Fixed total for the progress bar (heuristic)
    total = int(min(len(t1), len(t2), len(t3), len(t4)))
    bar_position = base_position + rank

    # pbar = tqdm(
    #     total=total,
    #     desc=f"[R{rank}] Matching TIME {desc}",
    #     position=bar_position,
    #     leave=True,
    #     dynamic_ncols=True,
    # )

    loop_count = 0

    while True:
        if i >= len(t1) or j >= len(t2) or k >= len(t3) or l >= len(t4):
            break

        dt12 = abs(t1[i] - t2[j]).astype("timedelta64[s]")
        dt13 = abs(t1[i] - t3[k]).astype("timedelta64[s]")
        dt14 = abs(t1[i] - t4[l]).astype("timedelta64[s]")

        if dt12 < 1 and dt13 < 1 and dt14 < 1:
            idx.append((i, j, k, l))
            i += 1
            j += 1
            k += 1
            l += 1
        else:
            # advance the dataset with the earliest time
            tvals = [t1[i], t2[j], t3[k], t4[l]]
            imin = int(np.argmin(tvals))
            if imin == 0:
                i += 1
            elif imin == 1:
                j += 1
            elif imin == 2:
                k += 1
            else:
                l += 1

        loop_count += 1
        # if loop_count <= total:
        #     pbar.update(1)

    #pbar.close()

    if len(idx) == 0:
        print(f'[R{rank}] no matches found for {desc}')
        sys.stdout.flush()
        return None, None, None, None
    else:
        print(f'[R{rank}] {len(idx)} matches found for {desc}')
        sys.stdout.flush()

        
    idx = np.array(idx, dtype=int)
    return (
        ds1.isel(TIME=idx[:, 0]),
        ds2.isel(TIME=idx[:, 1]),
        ds3.isel(TIME=idx[:, 2]),
        ds4.isel(TIME=idx[:, 3]),
    )


# ---------------------------------------------------------------------
# Main per-location routine
# ---------------------------------------------------------------------
def process_location(lat: float, lon: float, bar_base_position: int):
    """
    For a given TAO position (lat, lon), load concatenated WIND/AIRT/SST/RH,
    align in time, run COARE3.5, and write 10 m wind products to NetCDF.
    """
    prefix = get_fileName_prefix(lon, lat)  # e.g. T_00N_095W
    out_file = OUT_DIR / f"{prefix}_{SUFFIX}.nc"

    if out_file.exists():
        print(f"[R{rank}] Skip {prefix} (already done)")
        sys.stdout.flush()
        return

    wind_f = find_concat_file("WIND", prefix)
    airt_f = find_concat_file("AIRT", prefix)
    sst_f  = find_concat_file("SST",  prefix)
    rh_f   = find_concat_file("RH",   prefix)

    if None in (wind_f, airt_f, sst_f, rh_f):
        print(f"[R{rank}] Missing input files for {prefix}")
        sys.stdout.flush()
        return

    print(f"[R{rank}] Processing {prefix}")
    sys.stdout.flush()

    ds_wind = convert_to_datetime(xr.open_dataset(wind_f, decode_times=True))
    ds_airt = convert_to_datetime(xr.open_dataset(airt_f, decode_times=True))
    ds_sst  = convert_to_datetime(xr.open_dataset(sst_f,  decode_times=True))
    ds_rh   = convert_to_datetime(xr.open_dataset(rh_f,   decode_times=True))

    ds_wind = ds_wind.sortby("TIME").load()
    ds_airt = ds_airt.sortby("TIME").load()
    ds_sst  = ds_sst.sortby("TIME").load()
    ds_rh   = ds_rh.sortby("TIME").load()

    ds_wind = remove_duplicate_in_time(ds_wind)
    ds_airt = remove_duplicate_in_time(ds_airt)
    ds_sst  = remove_duplicate_in_time(ds_sst)
    ds_rh   = remove_duplicate_in_time(ds_rh)
                             
    # While-loop matching with progress bar aligned to base_position + rank
    ds_wind, ds_sst, ds_airt, ds_rh = select_matching_time(
        ds_wind,
        ds_sst,
        ds_airt,
        ds_rh,
        time_var="TIME",
        desc=f"{prefix}",
        base_position=bar_base_position,
    )

    if ds_wind is None:
        print(f"[R{rank}] No matching times for {prefix}")
        sys.stdout.flush()
        return

    all_ds = xr.merge([ds_wind, ds_sst, ds_airt, ds_rh])

    # Extract inputs for COARE
    try:
        speed = all_ds["WSPD"].sel(HEIGHT=4.0).values
        rh    = all_ds["RELH"].sel(HEIGHT=3.0).values
        sst   = all_ds["SST"].sel(DEPTH=1.0).values
        airt  = all_ds["AIRT"].sel(HEIGHT=3.0).values
    except KeyError as e:
        print(f"[R{rank}] Missing variable/level for {prefix}: {e}")
        sys.stdout.flush()
        return

    # Run COARE 3.5
    coare_out = coare35vn(speed, airt, rh, sst, zu=4.0, zt=3.0, zq=3.0)

    # COARE output: assuming index 0 = U10N, 1 = U10
    U10N = coare_out[0, :]
    U10  = coare_out[1, :]

    time = all_ds["TIME"].values

    # create a new dataset to put the neutral wind speeds at 10m
    # If you all_ds['WSPD_10N'] = DataArray at 10m it will put the WSPD_10N and WSPD_10 at 10m
    # because all_ds has HEIGHT 3 and 4 only.
    nds = xr.Dataset()
    
    nds["WSPD_10N"] = xr.DataArray(
        np.array([U10N]).T, 
        dims = ['TIME','HEIGHT'],
        coords = {'TIME': time,
                  'HEIGHT': [10.0]},
        attrs = {'units': 'meters/second',
                 'long_name': '10 m neutral winds from COARE 3.5',
                 'vars_used_to_calculate': 'SST RH AIRT WSPD',
                },
    )

    nds["WSPD_10"] = xr.DataArray(
        np.array([U10]).T, 
        dims = ['TIME','HEIGHT'],
        coords = {'TIME': time,
                  'HEIGHT': [10.0]},
        attrs = {'units': 'meters/second',
                 'long_name': '10 m winds from COARE 3.5',
                 'vars_used_to_calculate': 'SST RH AIRT WSPD',
                },
    )

    # merge the old and new dataset
    all_ds = xr.merge((all_ds, nds))
    all_ds.to_netcdf(out_file, unlimited_dims="TIME")
    all_ds.close()
    nds.close()

    print(f"[R{rank}] Wrote {out_file}")
    sys.stdout.flush()


# ---------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------
def main():
    # TAO positions (your standard TAO grid)
    lat_list = [-9, -8, -5, -2, 0, 2, 5, 8, 9]
    lon_list = [-95, -110, -125, -140, -155, -170, -180, 165]

    my_tasks = divide_tasks(lat_list, lon_list)

    if rank == 0:
        print(f"Running COARE neutral winds with {nprocs} MPI ranks")
        sys.stdout.flush()

    # Make sure everyone has printed header / initialized before cursor query
    comm.Barrier()

    # Rank 0 queries the terminal for current cursor row
    if rank == 0:
        base_row = get_cursor_row()
    else:
        base_row = 0

    # Broadcast base row to all ranks
    base_row = comm.bcast(base_row, root=0)

    # Optional: leave one line below header before progress bars
    bar_base_position = base_row + 5

    for nt in range(len(my_tasks)):
        lat, lon = my_tasks[nt]
        process_location(lat, lon, nt*(nprocs+2) + bar_base_position)


if __name__ == "__main__":
    main()
