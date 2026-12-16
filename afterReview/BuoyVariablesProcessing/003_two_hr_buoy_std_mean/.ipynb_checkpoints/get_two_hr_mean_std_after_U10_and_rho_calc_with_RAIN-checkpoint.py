#!/usr/bin/env python3
"""
Compute 2-hour running mean and standard deviation for TAO buoy variables
using MPI for parallelization.

Input:
    For each TAO position, we expect an input NetCDF from the neutral-wind
    script, stored in:

        ROOT_DIR / "10NWINDS_WIND_AIRT_SST_RH" / "{prefix}_10NWINDS_WIND_AIRT_SST_RH.nc"

    where `prefix` is, e.g., "T_00N_095W".

This script:
    * Applies QC masks and NaN/outlier filters to:
          WSPD (HEIGHT=4 m)
          WDIR (HEIGHT=4 m)
          SST  (DEPTH=1 m)
          AIRT (HEIGHT=3 m)
          RELH (HEIGHT=3 m)
    * Rotates WDIR and computes:
          cosWDIR, sinWDIR
          U10N_x, U10N_y   (components of neutral 10 m wind)
    * Detects time gaps (non ~10-minute steps) and masks a neighborhood
      around those indices in the running statistics.
    * Computes 2-hour (12×10 min) running mean and std-dev for:
          WSPD, WSPD_10N, SST, AIRT, RELH,
          U10N_x, U10N_y, cosWDIR, sinWDIR
    * Writes a new NetCDF per input file to:

        ROOT_DIR / "10NWINDS_WIND_AIRT_SST_RH_2HR_MEAN_VAR" /
            "{prefix}_10NWINDS_WIND_AIRT_SST_RH_2hrMeanVar.nc"
"""

import os
import sys
from pathlib import Path

import numpy as np
import xarray as xr
import pandas as pd
from scipy import signal
from glob import glob

from mpi4py import MPI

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
         "/downloads/")
    .resolve()
)

# Input: neutral-wind products
IN_DIR = ROOT_DIR / "ERAslp_density_RAIN_stressEqWnd"
IN_FORMAT ="ERAslp_density_RAIN_stressEqWnd"

# Output: 2-hour mean/std
OUT_DIR = ROOT_DIR / "10SWINDS_10NWINDS_WIND_AIRT_SST_RH_RAIN_2HR_MEAN_VAR"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_FORMAT = "10SWINDS_10NWINDS_WIND_AIRT_SST_RH_RAIN_2HR_MEAN_VAR"


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def running_mean_std_1d(arr, ksize=12):
    """
    Compute running mean and std-dev using 1D convolution with a
    boxcar kernel of length `ksize`.

    Parameters
    ----------
    arr : 1D numpy array
    ksize : int

    Returns
    -------
    mean : 1D numpy array
    std  : 1D numpy array
    """
    kernel = np.ones(ksize, dtype=float)
    kernel /= kernel.sum()

    arr_bar = signal.convolve(arr, kernel, mode="same")
    arr_sq_bar = signal.convolve(arr**2, kernel, mode="same")
    arr_var = arr_sq_bar - arr_bar**2
    arr_std = np.sqrt(np.maximum(arr_var, 0.0))  # avoid tiny negatives

    return arr_bar, arr_std


def split_files_among_ranks(file_list, rank, nprocs):
    """
    Split list of files among MPI ranks using numpy.array_split.
    """
    file_list = np.array(file_list, dtype=object)
    chunks = np.array_split(file_list, nprocs)
    my_files = list(chunks[rank])
    return my_files


# ---------------------------------------------------------------------
# Main processing for one file
# ---------------------------------------------------------------------
def process_file(in_path: Path):
    """
    Process a single neutral-wind file: QC filter, compute 2h mean/std,
    and write output.

    Parameters
    ----------
    in_path : Path
        Path to input NetCDF file in IN_DIR.
    """
    prefix = in_path.stem.replace(f"_{IN_FORMAT}", "")
    out_name = in_path.stem + f"_{OUT_FORMAT}.nc"
    out_path = OUT_DIR / out_name

    if out_path.exists():
        print(f"[R{rank}] Skipping {in_path.name} (already processed)")
        sys.stdout.flush()
        return

    print(f"[R{rank}] Processing {in_path.name}")
    sys.stdout.flush()
    ds = xr.open_dataset(in_path)

    # Sort by TIME for safety
    ds = ds.sortby("TIME")

    # -----------------------------------------------------------------
    # Build QC mask
    # -----------------------------------------------------------------
    # Accept QC flags 1 or 2 for all the key variables
    try:
        qc_wspd = ds["WSPD_QC"].sel(HEIGHT=4).isin([1, 2]).values
        qc_wdir = ds["WDIR_QC"].sel(HEIGHT=4).isin([1, 2]).values
        qc_sst  = ds["SST_QC"].sel(DEPTH=1).isin([1, 2]).values
        qc_relh = ds["RELH_QC"].sel(HEIGHT=3).isin([1, 2]).values
        qc_airt = ds["AIRT_QC"].sel(HEIGHT=3).isin([1, 2]).values
        qc_rain = ds["RAIN_QC"].sel(HEIGHT=3).isin([1, 2]).values
    except KeyError as e:
        print(f"[R{rank}] Missing QC variable in {in_path.name}: {e}")
        sys.stdout.flush()
        ds.close()
        return

    select_mask = qc_wspd & qc_wdir & qc_sst & qc_relh & qc_airt

    # -----------------------------------------------------------------
    # NaN mask and gross-value checks
    # -----------------------------------------------------------------
    wspd = ds["WSPD"].sel(HEIGHT=4).values
    wdir = ds["WDIR"].sel(HEIGHT=4).values
    sst  = ds["SST"].sel(DEPTH=1).values
    airt = ds["AIRT"].sel(HEIGHT=3).values
    relh = ds["RELH"].sel(HEIGHT=3).values
    rain = ds["RAIN"].sel(HEIGHT=3).values

    nan_mask = (
        ~np.isnan(wspd)
        & ~np.isnan(wdir)
        & ~np.isnan(sst)
        & ~np.isnan(airt)
        & ~np.isnan(relh)
        & ~np.isnan(rain)
    )

    gross_mask = (
        (np.abs(wspd) < 1000)
        & (np.abs(wdir) < 1000)
        & (np.abs(sst)  < 1000)
        & (np.abs(airt) < 1000)
        & (np.abs(relh) < 1000)
        & (np.abs(rain) <= 10)
        & (np.abs(rain) >= -2)
    )

    select_mask = select_mask & nan_mask & gross_mask

    indices = np.where(select_mask)[0]
    if len(indices) == 0:
        print(f"[R{rank}] No valid samples after QC/masks in {in_path.name}")
        sys.stdout.flush()
        ds.close()
        return

    # Keep only valid times
    ds = ds.isel(TIME=indices)

    # -----------------------------------------------------------------
    # Time step / gap detection
    # -----------------------------------------------------------------
    time = pd.to_datetime(ds["TIME"].values)
    if len(time) < 2:
        print(f"[R{rank}] Not enough TIME points in {in_path.name}")
        sys.stdout.flush()
        ds.close()
        return

    delta = np.diff(time).astype("timedelta64[s]")

    # For 10-min data, we expect ~600 s; consider 508–602 s as "ok"
    bad_dt_mask = (np.abs(delta) > np.timedelta64(602, "s")) | \
                  (np.abs(delta) < np.timedelta64(508, "s"))

    # Indices after which a gap / irregularity occurs
    stop_indices = np.where(bad_dt_mask)[0] + 1
    # Also treat the very first point as a "boundary" for masking logic
    stop_indices = np.concatenate(([0], stop_indices))

    # -----------------------------------------------------------------
    # Wind direction rotation and derived variables
    # -----------------------------------------------------------------
    # Rotate WDIR -> to have direction 0 deg pointing east and 90 deg pointing north:
    ds["WDIR"] = ((-ds["WDIR"] + 90.0) + 360.0) % 360.0

    # cosWDIR and sinWDIR 
    ds['cosWDIR'] = np.cos(np.deg2rad(ds['WDIR']))
    ds['sinWDIR'] = np.sin(np.deg2rad(ds['WDIR']))
    ds['U10N_x'] = ds.WSPD_10N.sel(HEIGHT=[10]) * ds.cosWDIR.sel(HEIGHT=4)
    ds['U10N_y'] = ds.WSPD_10N.sel(HEIGHT=[10]) * ds.sinWDIR.sel(HEIGHT=4)
    ds['SST - AIRT'] = ds.SST.sel(DEPTH=1) - ds.AIRT.sel(HEIGHT=3)
    ds['UWND_10S'] = ds.WSPD_10S * ds.cosWDIR.sel(HEIGHT=4)
    ds['VWND_10S'] = ds.WSPD_10S * ds.sinWDIR.sel(HEIGHT=4)

    # -----------------------------------------------------------------
    # Variables to compute stats on
    # -----------------------------------------------------------------
    vars_to_process = [
        "WSPD", "WSPD_10N", "SST", "AIRT", "RELH", "SST - AIRT", "WSPD_10S", "RAIN",
        "UWND_10S", "VWND_10S", "rho", "slp", "U10N_x", "U10N_y", "cosWDIR", "sinWDIR",
    ]

    # Map each variable to the selection of HEIGHT/DEPTH (if needed)
    level_sel = {
        "WSPD":      {"HEIGHT": 4.0},
        "cosWDIR":   {"HEIGHT": 4.0},
        "sinWDIR":   {"HEIGHT": 4.0},
        "WSPD_10N":  {"HEIGHT": 10.0},          
        "U10N_x":    {"HEIGHT": 10.0},
        "U10N_y":    {"HEIGHT": 10.0},
        "SST":       {"DEPTH" : 1.0},
        "AIRT":      {"HEIGHT": 3.0},
        "RELH":      {"HEIGHT": 3.0},
        "RAIN":      {"HEIGHT": 3.0},
        "SST - AIRT": None,
        "WSPD_10S":   None,
        "UWND_10S":   None,
        "VWND_10S":   None,
        "rho":        None,
        "slp":        None,
    }

    ksize = 12  # 12×10 min = 2 hours
    hksize = ksize // 2
    
    for var in vars_to_process:
        if var not in ds:
            print(f"[R{rank}] Variable {var} not found in {in_path.name}, skipping it.")
            sys.stdout.flush()
            continue

        print(f"[R{rank}]   Computing 2h mean/std for {var} in {in_path.name}")
        sys.stdout.flush()

        sel = level_sel.get(var, None)
        xarr = ds[var]
        if sel is not None:
            xarr = xarr.sel(**sel)

        # Squeeze out singleton HEIGHT/DEPTH if present
        xarr = xarr.squeeze(drop=True)

        # Ensure 1D over TIME
        if xarr.ndim != 1 or "TIME" not in xarr.dims:
            print(f"[R{rank}]   {var}: unexpected dims {xarr.dims}, skipping.")
            sys.stdout.flush()
            continue

        np_arr = xarr.values.astype(float)

        # Running mean / std
        arr_bar, arr_std = running_mean_std_1d(np_arr, ksize=ksize)

        # Mask neighborhoods around stop_indices (gap boundaries)
        arr_len = len(np_arr)
        for idx_stop in stop_indices:
            start = idx_stop - hksize - 1
            end   = idx_stop + hksize + 2
            if start < 0:
                start = 0
            if end > arr_len:
                end = arr_len
            arr_bar[start:end] = np.nan
            arr_std[start:end] = np.nan

        mean_da = xr.DataArray(
            arr_bar,
            dims=["TIME"],
            coords={"TIME": xarr["TIME"]},
            attrs={"statistic": f"running mean with {ksize}×10 min using convolution"},
        )
        std_da = xr.DataArray(
            arr_std,
            dims=["TIME"],
            coords={"TIME": xarr["TIME"]},
            attrs={"statistic": f"running std. dev with {ksize}×10 min using convolution"},
        )

        ds[f"mean_{var}"] = mean_da
        ds[f"std_{var}"] = std_da

    # -----------------------------------------------------------------
    # Write output
    # -----------------------------------------------------------------
    ds.to_netcdf(out_path, unlimited_dims="TIME")
    ds.close()
    print(f"[R{rank}] Wrote {out_path.name}")
    sys.stdout.flush()


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main():
    # Find all neutral-wind files to process
    pattern = str(IN_DIR / f"*_{IN_FORMAT}.nc")
    file_list = sorted(glob(pattern))

    if rank == 0:
        print(f"Found {len(file_list)} input files in {IN_DIR}")
        sys.stdout.flush()
    if not file_list:
        return

    my_files = split_files_among_ranks(file_list, rank, nprocs)

    print(f"[R{rank}] Assigned {len(my_files)} files")
    sys.stdout.flush()
    for f in my_files:
        process_file(Path(f))


if __name__ == "__main__":
    main()
