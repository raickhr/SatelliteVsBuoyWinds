#!/usr/bin/env python3
"""
Utility functions for consolidating TRMM–TAO–ERA5 matchups.

This module provides:

- Filename / angular helpers.
- Deployment index handling.
"""

import os
from pathlib import Path

import numpy as np
from numpy import sin, cos
import xarray as xr

EARTH_RADIUS_KM = 6371.0


# =============================================================================
# SMALL HELPERS
# =============================================================================


def get_fileName_prefix(lon: float, lat: float) -> str:
    """
    Build TAO-like filename prefix from signed lon/lat.

    Examples
    --------
    lat = -9, lon = -95  -> 'T_09S_095W'
    lat =  2, lon = 165  -> 'T_02N_165E'
    """
    lat_units = "S" if lat < 0 else "N"
    lon_units = "W" if lon < 0 else "E"

    lat_deg = int(abs(lat))
    lon_deg = int(abs(lon))

    return f"T_{lat_deg:02d}{lat_units}_{lon_deg:03d}{lon_units}"


# ================ DISTANCE FUNCTION ==================
def get_great_circle_distance(lat1, lon1, lat2, lon2):
    d_lambda = np.deg2rad(np.abs(lon2 - lon1))
    phi1, phi2 = np.deg2rad(lat1), np.deg2rad(lat2)

    num = (cos(phi2) * sin(d_lambda))**2 + (cos(phi1) * sin(phi2) - sin(phi1) * cos(phi2) * cos(d_lambda))**2
    num = np.sqrt(num)
    denom = sin(phi1) * sin(phi2) + cos(phi1) * cos(phi2) * cos(d_lambda)
    dsigma = np.arctan2(num, denom)

    return EARTH_RADIUS_KM * dsigma

# =============================================================================
# STEP 1a: DEPLOYMENT INDEX AND AMBIGUITY HELPERS
# =============================================================================


def add_deployment_index(
    subds: xr.Dataset,
    lat: float,
    lon: float,
    dep_root: Path,
    dep_format: str,
    time_var = "TRMM_TIME",
) -> xr.Dataset:
    """
    Add 'Deployment index' to subds based on deployment coverage files.

    Parameters
    ----------
    subds : xr.Dataset
        Subset dataset defined on TRMM_TIME.
    lat, lon : float
        Signed TAO buoy coordinates.
    dep_root : Path
        Root directory containing deployment NetCDFs.
    dep_format : str
        Deployment file suffix, e.g. 'deployments_WIND'.

    Returns
    -------
    xr.Dataset
        Same dataset with an integer 'Deployment index' variable added
        (if deployment file exists). If not found, subds is returned unchanged.
    """
    prefix = get_fileName_prefix(lon, lat)
    dep_dir = dep_root / prefix
    dep_fname = dep_dir / f"{prefix}_{dep_format}.nc"

    if not os.path.isfile(dep_fname):
        # No deployment info for this location; just return subds
        return subds

    dep_ds = xr.open_dataset(dep_fname)
    start_dates = dep_ds["coverage_start"].values
    end_dates = dep_ds["coverage_end"].values
    dep_ds.close()

    nt = subds.sizes[time_var]
    dep_num = np.zeros(nt, dtype=int)

    # NOTE: we start at i=1 to mirror your original logic
    c = 1
    for i in range(1, len(start_dates)):
        mask = (subds[time_var] >= start_dates[i]) & (
            subds[time_var] <= end_dates[i]
        )
        dep_num[mask] = c
        c += 1

    subds["Deployment index"] = xr.DataArray(dep_num, dims=[time_var])
    return subds



def add_TRMM_variables(
    full_ds: xr.Dataset,
    subds: xr.Dataset,
    sat_vars,
    time_var = "TRMM_TIME",
) -> xr.Dataset:

    #TRMM DATA
    # sat_vars = [
    #     "nearSurfRain", #(TRMM_TIME, nray) ;
    #     "e_SurfRain", #(TRMM_TIME, nray) ;
    # 	"rainAve", #(TRMM_TIME, nray, fakeDim8) ;
    # 	"rainFlag", #(TRMM_TIME, nray) ;
    # 	"rainType", #(TRMM_TIME, nray) ;
    # 	"rain", #(TRMM_TIME, nray, ncell1) ;
    # 	"Latitude", #(TRMM_TIME, nray) ;
    # 	"Longitude", #(TRMM_TIME, nray) ;
    # ]

    lat = full_ds["LATITUDE"].values
    lon = full_ds["LONGITUDE"].values
    lon360 = (lon + 360) % 360
    
    trmm_lat = full_ds["Latitude"].to_numpy()
    trmm_lon = np.mod(full_ds["Longitude"].to_numpy() + 360, 360)
    
    dist = get_great_circle_distance(lat, lon360, trmm_lat, trmm_lon)
    
    valid_rows = np.any(np.isfinite(dist), axis=1)
    
    ray_index = np.full(dist.shape[0], 0, dtype=int)   # temporary safe filler
    dist_1d = np.full(dist.shape[0], np.nan, dtype=float)
    
    if np.any(valid_rows):
        ray_index_valid = np.nanargmin(dist[valid_rows], axis=1)
        ray_index[valid_rows] = ray_index_valid
        dist_1d[valid_rows] = dist[valid_rows, ray_index_valid]
    
    sat_ds = full_ds[sat_vars].isel(
        nray=xr.DataArray(ray_index, dims="TRMM_TIME")
    )
    
    # Mask invalid rows after selection
    sat_ds = sat_ds.where(xr.DataArray(valid_rows, dims="TRMM_TIME"), drop=False)
    subds = subds.assign(nearest_dist=("TRMM_TIME", dist_1d))
    
    return xr.merge((subds, sat_ds), compat="override")


def select_good_matchups_for_tseries(
    ds_all: xr.Dataset
) -> xr.Dataset:
    """
    Apply QC filters to select "good" TAO–satellite matchups.

    Criteria
    --------
    - TAO QC flags in {1, 2} for:
        * WSPD_QC, WDIR_QC, SST_QC, RELH_QC, AIRT_QC
      (variables missing from the dataset are ignored with a warning.)
    
    Parameters
    ----------
    ds_all : xr.Dataset
        Input dataset with dimension 'count'.
    
    Returns
    -------
    xr.Dataset
        Subset of ds_all with only "good" matchups along dimension 'count'.
    """
    if "count" not in ds_all.sizes:
        raise ValueError("Expected a 'count' dimension in the dataset for matchup indexing.")

    n_all = ds_all.sizes["count"]
    if n_all == 0:
        print("select_good_matchups: dataset is empty (count=0). Returning as is.")
        return ds_all

    # Start with all-True mask, then AND in each condition
    select_mask = np.ones(n_all, dtype=bool)

    # TAO QC variables and their required good values
    qc_vars = ["WSPD_QC", "WDIR_QC", "SST_QC", "RELH_QC", "AIRT_QC"]
    good_vals = [1, 2]

    print("Applying TAO QC filters (flags in {1, 2})...")
    for qc_name in qc_vars:
        if qc_name not in ds_all:
            print(f"  Warning: QC variable '{qc_name}' not found, skipping this filter.")
            continue

        qc_da = ds_all[qc_name].isel(TIME_DELTA_SEC = 36)
        # isin(...) returns False for NaN, which is what we want here
        this_mask = qc_da.isin(good_vals).to_numpy()
        select_mask &= this_mask
        n_fail = np.count_nonzero(~this_mask)
        print(f"  {qc_name:8s}: {n_fail:6d} samples fail QC (including NaNs).")

    # Summary
    n_good = np.count_nonzero(select_mask)
    print(
        f"\nselect_good_matchups: {n_good} / {n_all} records "
        f"({100.0 * n_good / n_all:.2f}%) pass all active QC filters."
    )

    # If nothing is good, return an empty selection rather than error
    if n_good == 0:
        print("  Warning: no records passed QC; returning empty selection.")
        return ds_all.isel(count=[])

    # Apply selection
    return ds_all.isel(count=select_mask)

def drop_nan_in_key_vars_for_tseries(ds: xr.Dataset, var_list) -> xr.Dataset:
    """
    Drop samples (along 'count') where any variable in var_list is NaN.

    Parameters
    ----------
    ds : xr.Dataset
        Input dataset with a 'count' dimension.
    var_list : list of str
        Variable names to check. Any sample where *any* of these
        variables is NaN will be removed.

    Returns
    -------
    xr.Dataset
        Dataset restricted to samples where all `var_list` variables
        are non-NaN along 'count'.
    """
    if "count" not in ds.dims:
        raise ValueError("drop_nan_in_key_vars expects a 'count' dimension in the dataset.")

    if not var_list:
        # Nothing to do
        return ds

    print("Dropping NaN values in variables")

    # Start with the first variable
    var0 = var_list[0]
    if var0 not in ds:
        raise KeyError(f"Variable '{var0}' not found in dataset.")

    mask = np.isnan(ds[var0].isel(TIME_DELTA_SEC = 36).to_numpy())

    if mask.ndim != 1:
        raise ValueError(f"Variable '{var0}' is not 1D over 'count' (shape={mask.shape}).")

    print(f"{'-'*15:15s}-----{'-'*13:13s}")
    print(f"{'Variable':15s}     {'Number of NaN':13s}")
    print(f"{'-'*15:15s}-----{'-'*13:13s}")
    print(f"{var0:15s}     {np.sum(mask):13d}")

    # Accumulate NaNs from the rest of the variables
    for var in var_list[1:]:
        if var not in ds:
            raise KeyError(f"Variable '{var}' not found in dataset.")

        if len(ds[var].sizes) == 1:
            arr = ds[var].to_numpy()
        else:  
            arr = ds[var].isel(TIME_DELTA_SEC = 36).to_numpy()
        if arr.ndim != 1:
            raise ValueError(f"Variable '{var}' is not 1D over 'count' (shape={arr.shape}).")

        old = np.sum(mask)
        mask = np.logical_or(mask, np.isnan(arr))
        print(f"{var:15s}     {np.sum(mask) - old:13d}")

    print(f"{'Total':15s}     {np.sum(mask):13d}")
    print(f"{'-'*15:15s}-----{'-'*13:13s}")

    # Keep only samples where mask is False (no NaNs in any key variable)
    ds_clean = ds.isel(count=~mask)
    return ds_clean