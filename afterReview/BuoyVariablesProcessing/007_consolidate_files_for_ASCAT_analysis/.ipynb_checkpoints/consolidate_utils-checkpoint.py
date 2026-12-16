#!/usr/bin/env python3
"""
Utility functions for consolidating ASCAT–TAO–GLORYS–WAVE–ERA5 matchups.

This module provides:

- Filename / angular helpers.
- Deployment index handling.
- ASCAT ambiguity diagnostics.
- Rain-flag decoding and "good matchup" selection.
- Direction and difference diagnostics.
"""

import os
from pathlib import Path

import numpy as np
import xarray as xr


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


def angular_diff_deg(a, b):
    """
    Minimal signed angular difference (a - b) in degrees, in (-180, 180].

    Works with numpy / xarray objects.
    """
    diff = (a - b + 360.0) % 360.0
    diff = xr.where(diff > 180.0, diff - 360.0, diff)
    return diff


# =============================================================================
# STEP 1a: DEPLOYMENT INDEX
# =============================================================================


def add_deployment_index(
    subds: xr.Dataset,
    lat: float,
    lon: float,
    dep_root: Path,
    dep_format: str,
    time_var = "AS_TIME",
) -> xr.Dataset:
    """
    Add 'Deployment index' to subds based on deployment coverage files.

    Parameters
    ----------
    subds : xr.Dataset
        Subset dataset defined on AS_TIME.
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


# =============================================================================
# STEP 2: RAIN FLAGS AND QUALITY SELECTION
# =============================================================================
def compute_rain_mask_ascat(
    ds_all: xr.Dataset,
    verbose: bool = True,
) -> xr.Dataset:
    """
    Decode ASCAT WVC quality flags, remove bad instrumental data, and add 'rainFlag'.

    This function:

    1) Removes samples affected by instrumental problems:
       - "beam_noise_content_above_threshold"
       - "not_enough_good_sigma0_for_wind_retrieval"

    2) Defines rainFlag using ONLY meteorological rain detection:
       - "rain_detected"

    Final meaning
    -------------
    - Samples with beam noise or sigma0 insufficiency are REMOVED from ds_all.
    - rainFlag = 1 means "rain_detected" (meteorological rain).
    - rainFlag = 0 means no rain detected, after removal of bad samples.

    Notes
    -----
    Bit positions are inferred from the `flag_masks` metadata, so this
    should remain correct even if the bit layout changes, as long as
    the meanings and masks are consistent.
    """

    # ------------------------------------------------------------------
    # 1) Decode metadata (meanings and bit positions)
    # ------------------------------------------------------------------
    meanings = ds_all.wvc_quality_flag.flag_meanings.strip().split()
    masks = ds_all.wvc_quality_flag.flag_masks
    
    # Infer number of bits from largest mask (ASCAT is typically 23 bits)
    max_mask = masks.max() if masks.size > 0 else 0
    n_bits = max(1, int(np.ceil(np.log2(max_mask + 1))))  # at least 1
    # For ASCAT this should be 23, but we don't hard-code it
    n_bits = max(n_bits, 23)

    # Binary string for each mask and position (index) of the '1' bit
    bin_strings = [f"{m:0{n_bits}b}" for m in masks]
    pos_dict = {
        meaning: bstr.find("1")
        for meaning, bstr in zip(meanings, bin_strings)
    }
    mask_dict = dict(zip(meanings, bin_strings))

    # ------------------------------------------------------------------
    # 2) Define which flags we use for:
    #    - hard rejection (instrumental problems)
    #    - rainFlag (meteorological rain)
    # ------------------------------------------------------------------
    rain_flags_to_use = ["rain_detected", "rain_flag_not_usable"]
    reject_flags_to_use = [
        "any_beam_noise_content_above_threshold",
        "not_enough_good_sigma0_for_wind_retrieval",
    ]

    # (Optional) sanity checks could go here if you want:
    # missing_rain = [f for f in rain_flags_to_use if f not in pos_dict]
    # missing_reject = [f for f in reject_flags_to_use if f not in pos_dict]
    # if missing_rain or missing_reject:
    #     raise ValueError(f"Missing ASCAT flags in metadata: "
    #                      f"rain={missing_rain}, reject={missing_reject}")

    # ------------------------------------------------------------------
    # 3) Build binary strings for each sample
    # ------------------------------------------------------------------
    flags_raw = ds_all["wvc_quality_flag"].to_numpy()
    flags_raw[np.isnan(flags_raw)] = 0
    flags_int = flags_raw.astype(int)
    flags_bin = np.array([f"{val:0{n_bits}b}" for val in flags_int])

    n_samples = ds_all.sizes["count"]

    # ------------------------------------------------------------------
    # 4) Build rejection mask (instrumental issues)
    # ------------------------------------------------------------------
    reject_mask = np.zeros(n_samples, dtype=bool)

    for key in reject_flags_to_use:
        pos = pos_dict.get(key, -1)
        if pos < 0:  # meaning not found or mask not 1-bit
            continue
        mask = np.array([row[pos] == "1" for row in flags_bin], dtype=bool)
        reject_mask |= mask

    keep_mask = ~reject_mask
    n_reject = np.count_nonzero(reject_mask)

    # Apply rejection to dataset
    ds_all = ds_all.isel(count=keep_mask)

    # ------------------------------------------------------------------
    # 5) Build rainFlag from meteorological rain only (rain_detected)
    # ------------------------------------------------------------------
    # Rebuild flags_bin for the kept samples, or just index into original
    flags_bin_kept = flags_bin[keep_mask]

    rain_mask = np.zeros(ds_all.sizes["count"], dtype=bool)
    for key in rain_flags_to_use:
        pos = pos_dict.get(key, -1)
        if pos < 0:
            continue
        mask = np.array([row[pos] == "1" for row in flags_bin_kept], dtype=bool)
        rain_mask |= mask

    ds_all["rainFlag"] = xr.DataArray(
        rain_mask.astype(int),
        dims=["count"],
        attrs={
            "definition": "1 = rain_detected (meteorological), 0 = no rain",
            "note": "samples with beam noise or sigma0 insufficiency have been removed",
        },
    )

    # ------------------------------------------------------------------
    # 6) Verbose summary
    # ------------------------------------------------------------------
    if verbose:
        print("\n=== ASCAT WVC rain / quality handling ===")

        print("\nASCAT WVC quality flags (wvc_quality_flag):")
        print(f"{'-'*45}-{'-'*18}--{'-----------'}")
        print(f"{'FLAG':45s} {'binary form':18s}  {'use-type'}")
        print(f"{'-'*45}-{'-'*18}--{'-----------'}")
        for key, bstr in mask_dict.items():
            if key in rain_flags_to_use:
                use = "RAIN"
            elif key in reject_flags_to_use:
                use = "REJECT"
            else:
                use = "no"
            print(f"{key:45s} {bstr:18s}  {use}")

        n_total = flags_bin.shape[0]
        print(
            f"\nInstrumental rejection: {n_reject} / {n_total} samples "
            f"({100.0 * n_reject / n_total:.2f}%) removed "
            f"(beam noise or sigma0 insufficiency)."
        )

        n_rain = np.count_nonzero(rain_mask)
        print(
            f"RainFlag (meteorological): {n_rain} / {ds_all.sizes['count']} "
            f"remaining samples flagged as rain-affected.\n"
        )

    return ds_all





def select_good_matchups(
    ds_all: xr.Dataset,
    use_rainflag: bool = False,
    rain_var: str = "rainFlag",
) -> xr.Dataset:
    """
    Apply QC filters to select "good" TAO–satellite matchups.

    Criteria
    --------
    - TAO QC flags in {1, 2} for:
        * WSPD_QC, WDIR_QC, SST_QC, RELH_QC, AIRT_QC
      (variables missing from the dataset are ignored with a warning.)
    - Optionally (if use_rainflag is True and `rain_var` exists):
        * No rain contamination: rainFlag == 0

    Parameters
    ----------
    ds_all : xr.Dataset
        Input dataset with dimension 'count'.
    use_rainflag : bool, default True
        If True and `rain_var` exists in ds_all, also require no rain contamination.
    rain_var : str, default 'rainFlag'
        Name of the rain flag variable (0/1) to use if `use_rainflag` is True.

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

        qc_da = ds_all[qc_name]
        # isin(...) returns False for NaN, which is what we want here
        this_mask = qc_da.isin(good_vals).to_numpy()
        select_mask &= this_mask
        n_fail = np.count_nonzero(~this_mask)
        print(f"  {qc_name:8s}: {n_fail:6d} samples fail QC (including NaNs).")

    # Optional rain flag condition
    if use_rainflag:
        if rain_var in ds_all:
            rain_da = ds_all[rain_var]
            # Treat NaNs as rain-affected (i.e., not acceptable)
            rain_arr = rain_da.to_numpy()
            rain_arr = np.nan_to_num(rain_arr, nan=1.0)  # NaN → 1 (rain)
            no_rain = (rain_arr == 0)
            select_mask &= no_rain
            n_rain = np.count_nonzero(~no_rain)
            print(f"  {rain_var:8s}: {n_rain:6d} samples flagged as rain-affected.")
        else:
            print(f"  Note: '{rain_var}' not found; skipping rain-based filtering.")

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

def select_good_matchups_for_tseries(
    ds_all: xr.Dataset,
    use_rainflag: bool = False,
    rain_var: str = "rainFlag",
) -> xr.Dataset:
    """
    Apply QC filters to select "good" TAO–satellite matchups.

    Criteria
    --------
    - TAO QC flags in {1, 2} for:
        * WSPD_QC, WDIR_QC, SST_QC, RELH_QC, AIRT_QC
      (variables missing from the dataset are ignored with a warning.)
    - Optionally (if use_rainflag is True and `rain_var` exists):
        * No rain contamination: rainFlag == 0

    Parameters
    ----------
    ds_all : xr.Dataset
        Input dataset with dimension 'count'.
    use_rainflag : bool, default True
        If True and `rain_var` exists in ds_all, also require no rain contamination.
    rain_var : str, default 'rainFlag'
        Name of the rain flag variable (0/1) to use if `use_rainflag` is True.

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

    # Optional rain flag condition
    if use_rainflag:
        if rain_var in ds_all:
            rain_da = ds_all[rain_var]
            # Treat NaNs as rain-affected (i.e., not acceptable)
            rain_arr = rain_da.isel(TIME_DELTA_SEC = 36).to_numpy()
            rain_arr = np.nan_to_num(rain_arr, nan=1.0)  # NaN → 1 (rain)
            no_rain = (rain_arr == 0)
            select_mask &= no_rain
            n_rain = np.count_nonzero(~no_rain)
            print(f"  {rain_var:8s}: {n_rain:6d} samples flagged as rain-affected.")
        else:
            print(f"  Note: '{rain_var}' not found; skipping rain-based filtering.")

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



def drop_nan_in_key_vars(ds: xr.Dataset, var_list) -> xr.Dataset:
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

    mask = np.isnan(ds[var0].to_numpy())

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

        arr = ds[var].to_numpy()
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



# =============================================================================
# STEP 3: DIRECTION & DIFFERENCE DIAGNOSTICS
# =============================================================================


def add_direction_diagnostics(ds: xr.Dataset) -> xr.Dataset:
    """
    Add direction-related diagnostics:

    - Rotate ASCAT direction to 0=East, 90=North.
    - Compute ASCAT 10 m components (U10N, V10N).
    - Compute absolute ASCAT winds by adding GLORYS currents.
    - Compute absolute ASCAT wind direction (signed, -180..180).
    - Compute vector-mean 10 m wind direction from mean_UWND_10N / mean_VWND_10N.
    """
    # Rotate ASCAT WDIR into (0 east, 90 north) convention
    ds["WDIR (ASCAT)"] = (-(ds["WDIR (ASCAT)"] - 90.0) + 360.0) % 360.0

    # 10 m QS components
    ds["UWND_10S (ASCAT)"] = ds["WSPD_10S (ASCAT)"] * np.cos(
        np.deg2rad(ds["WDIR (ASCAT)"])
    )
    ds["VWND_10S (ASCAT)"] = ds["WSPD_10S (ASCAT)"] * np.sin(
        np.deg2rad(ds["WDIR (ASCAT)"])
    )

    # Absolute QS wind (add GLORYS currents)
    ds["UWND (ASCAT) absolute"] = ds["UWND_10S (ASCAT)"] + ds["uo"]
    ds["VWND (ASCAT) absolute"] = ds["VWND_10S (ASCAT)"] + ds["vo"]

    abs_dir_qs = np.rad2deg(
        np.arctan2(ds["VWND (ASCAT) absolute"], ds["UWND (ASCAT) absolute"])
    )
    abs_dir_qs = (abs_dir_qs + 360.0) % 360.0
    abs_dir_qs = xr.where(abs_dir_qs > 180.0, abs_dir_qs - 360.0, abs_dir_qs)
    ds["WDIR (ASCAT) absolute"] = abs_dir_qs

    # Vector-mean 10 m wind direction (from mean_UWND_10N / mean_VWND_10N)
    mean_dir = np.rad2deg(np.arctan2(ds["mean_VWND_10N"], ds["mean_UWND_10N"]))
    mean_dir = (mean_dir + 360.0) % 360.0
    mean_dir = xr.where(mean_dir > 180.0, mean_dir - 360.0, mean_dir)
    ds["mean_WDIR_10N"] = mean_dir

    # Vector-mean 10 m wind direction (from mean_UWND_10S / mean_VWND_10S)
    mean_dir = np.rad2deg(np.arctan2(ds["mean_VWND_10S"], ds["mean_UWND_10S"]))
    mean_dir = (mean_dir + 360.0) % 360.0
    mean_dir = xr.where(mean_dir > 180.0, mean_dir - 360.0, mean_dir)
    ds["mean_WDIR_10S"] = mean_dir

    return ds


def add_difference_diagnostics(ds: xr.Dataset) -> xr.Dataset:
    """
    Add difference-related diagnostics:

    - Scalar speed difference (ASCAT - TAO) at 10 m.
    - Zonal/meridional component differences (ASCAT - TAO).
    - Direction differences (raw and absolute AS) vs TAO.
    - Wave spectrum directions and GLORYS currents vs mean wind direction.
    - Model (nudged) winds vs mean observed winds.
    """
    ds["WSPD_DIFF_10N (ASCAT - TAO)"] = (
        ds["WSPD_10S (ASCAT)"] - ds["WSPD_10N (TAO)"]
    )

    ds["WSPD_DIFF_10S (ASCAT - TAO)"] = (
        ds["WSPD_10S (ASCAT)"] - ds["WSPD_10S (TAO)"]
    )

    # Direction difference (raw ASCAT vs TAO)
    dir_diff = angular_diff_deg(ds["WDIR (ASCAT)"], ds["WDIR (TAO)"])
    ds["WDIR_DIFF (ASCAT - TAO)"] = dir_diff
    ds["cos(WDIR_DIFF (ASCAT - TAO))"] = np.cos(np.deg2rad(dir_diff))
    ds["sin(WDIR_DIFF (ASCAT - TAO))"] = np.sin(np.deg2rad(dir_diff))

    # Component differences
    ds["UWND_DIFF_10N (ASCAT - TAO)"] = (
        ds["UWND_10S (ASCAT)"] - ds["UWND_10N (TAO)"]
    )
    ds["VWND_DIFF_10N (ASCAT - TAO)"] = (
        ds["VWND_10S (ASCAT)"] - ds["VWND_10N (TAO)"]
    )

    ds["UWND_DIFF_10S (ASCAT - TAO)"] = (
        ds["UWND_10S (ASCAT)"] - ds["UWND_10S (TAO)"]
    )
    ds["VWND_DIFF_10S (ASCAT - TAO)"] = (
        ds["VWND_10S (ASCAT)"] - ds["VWND_10S (TAO)"]
    )

    # Direction difference using absolute AS winds
    dir_diff_abs = angular_diff_deg(ds["WDIR (ASCAT) absolute"], ds["WDIR (TAO)"])
    ds["WDIR_DIFF (ASCAT - TAO) absolute"] = dir_diff_abs
    ds["cos(WDIR_DIFF (ASCAT - TAO)) absolute"] = np.cos(
        np.deg2rad(dir_diff_abs)
    )
    ds["sin(WDIR_DIFF (ASCAT - TAO)) absolute"] = np.sin(
        np.deg2rad(dir_diff_abs)
    )

    ds["UWND_DIFF_10N (ASCAT - TAO) absolute"] = (
        ds["UWND (ASCAT) absolute"] - ds["UWND_10N (TAO)"]
    )
    ds["VWND_DIFF_10N (ASCAT - TAO) absolute"] = (
        ds["VWND (ASCAT) absolute"] - ds["VWND_10N (TAO)"]
    )

    ds["UWND_DIFF_10S (ASCAT - TAO) absolute"] = (
        ds["UWND (ASCAT) absolute"] - ds["UWND_10S (TAO)"]
    )
    ds["VWND_DIFF_10S (ASCAT - TAO) absolute"] = (
        ds["VWND (ASCAT) absolute"] - ds["VWND_10S (TAO)"]
    )

    # Wave directional spread vector and its angle
    ds["VSD"] = np.sqrt(ds["VSDX"] ** 2 + ds["VSDY"] ** 2)
    vsd_dir = (np.rad2deg(np.arctan2(ds["VSDY"], ds["VSDX"])) + 360.0) % 360.0
    ds["VSD_DIR"] = vsd_dir
    ds["VSD_DIR - mean_WDIR_10N"] = angular_diff_deg(vsd_dir, ds["mean_WDIR_10N"])
    ds["VSD_DIR - mean_WDIR_10S"] = angular_diff_deg(vsd_dir, ds["mean_WDIR_10S"])

    # Ocean current magnitude and direction
    ds["OCN_CUR"] = np.sqrt(ds["uo"] ** 2 + ds["vo"] ** 2)
    ocn_dir = (np.rad2deg(np.arctan2(ds["vo"], ds["uo"])) + 360.0) % 360.0
    ds["OCN_CUR_DIR"] = ocn_dir
    ds["OCN_CUR_DIR - mean_WDIR_10N"] = angular_diff_deg(
        ocn_dir, ds["mean_WDIR_10N"]
    )

    ds["OCN_CUR_DIR - mean_WDIR_10S"] = angular_diff_deg(
        ocn_dir, ds["mean_WDIR_10S"]
    )

    # Various wave-mean wind direction differences
    for var in ["VMDR_WW", "VPED", "VMDR", "VMDR_SW1", "VMDR_SW2"]:
        if var in ds:
            ds[f"{var} - mean_WDIR_10N"] = angular_diff_deg(
                ds[var], ds["mean_WDIR_10N"]
            )

    for var in ["VMDR_WW", "VPED", "VMDR", "VMDR_SW1", "VMDR_SW2"]:
        if var in ds:
            ds[f"{var} - mean_WDIR_10S"] = angular_diff_deg(
                ds[var], ds["mean_WDIR_10S"]
            )

    # Model (nudged) winds vs mean observed WSPD/Wdir
    ds["model_dir - mean_WDIR_10N"] = angular_diff_deg(
        ds["model_dir"], ds["mean_WDIR_10N"]
    )
    ds["model_speed - mean_WSPD_10N"] = (
        ds["model_speed"] - ds["mean_WSPD_10N"]
    )

    ds["model_dir - mean_WDIR_10S"] = angular_diff_deg(
        ds["model_dir"], ds["mean_WDIR_10S"]
    )
    ds["model_speed - mean_WSPD_10S"] = (
        ds["model_speed"] - ds["mean_WSPD_10S"]
    )

    

    return ds


def add_difference_diagnostics_for_tseries(ds: xr.Dataset) -> xr.Dataset:
    """
    Add difference-related diagnostics:

    - Scalar speed difference (ASCAT - TAO) at 10 m.
    - Zonal/meridional component differences (ASCAT - TAO).
    - Direction differences (raw and absolute AS) vs TAO.
    - Wave spectrum directions and GLORYS currents vs mean wind direction.
    - Model (nudged) winds vs mean observed winds.
    """
    ds["WSPD_DIFF_10N (ASCAT - TAO)"] = (
        ds["WSPD_10S (ASCAT)"] - ds["WSPD_10N (TAO)"].isel(TIME_DELTA_SEC = 36)
    )

    ds["WSPD_DIFF_10S (ASCAT - TAO)"] = (
        ds["WSPD_10S (ASCAT)"] - ds["WSPD_10S (TAO)"].isel(TIME_DELTA_SEC = 36)
    )

    # Direction difference (raw ASCAT vs TAO)
    dir_diff = angular_diff_deg(ds["WDIR (ASCAT)"], ds["WDIR (TAO)"].isel(TIME_DELTA_SEC = 36))
    ds["WDIR_DIFF (ASCAT - TAO)"] = dir_diff
    ds["cos(WDIR_DIFF (ASCAT - TAO))"] = np.cos(np.deg2rad(dir_diff))
    ds["sin(WDIR_DIFF (ASCAT - TAO))"] = np.sin(np.deg2rad(dir_diff))

    # Component differences
    ds["UWND_DIFF_10N (ASCAT - TAO)"] = (
        ds["UWND_10S (ASCAT)"] - ds["UWND_10N (TAO)"].isel(TIME_DELTA_SEC = 36)
    )
    ds["VWND_DIFF_10N (ASCAT - TAO)"] = (
        ds["VWND_10S (ASCAT)"] - ds["VWND_10N (TAO)"].isel(TIME_DELTA_SEC = 36)
    )

    ds["UWND_DIFF_10S (ASCAT - TAO)"] = (
        ds["UWND_10S (ASCAT)"] - ds["UWND_10S (TAO)"].isel(TIME_DELTA_SEC = 36)
    )
    ds["VWND_DIFF_10S (ASCAT - TAO)"] = (
        ds["VWND_10S (ASCAT)"] - ds["VWND_10S (TAO)"].isel(TIME_DELTA_SEC = 36)
    )

    # Direction difference using absolute AS winds
    dir_diff_abs = angular_diff_deg(ds["WDIR (ASCAT) absolute"], ds["WDIR (TAO)"].isel(TIME_DELTA_SEC = 36))
    ds["WDIR_DIFF (ASCAT - TAO) absolute"] = dir_diff_abs
    ds["cos(WDIR_DIFF (ASCAT - TAO)) absolute"] = np.cos(
        np.deg2rad(dir_diff_abs)
    )
    ds["sin(WDIR_DIFF (ASCAT - TAO)) absolute"] = np.sin(
        np.deg2rad(dir_diff_abs)
    )

    ds["UWND_DIFF_10N (ASCAT - TAO) absolute"] = (
        ds["UWND (ASCAT) absolute"] - ds["UWND_10N (TAO)"].isel(TIME_DELTA_SEC = 36)
    )
    ds["VWND_DIFF_10N (ASCAT - TAO) absolute"] = (
        ds["VWND (ASCAT) absolute"] - ds["VWND_10N (TAO)"].isel(TIME_DELTA_SEC = 36)
    )

    ds["UWND_DIFF_10S (ASCAT - TAO) absolute"] = (
        ds["UWND (ASCAT) absolute"] - ds["UWND_10S (TAO)"].isel(TIME_DELTA_SEC = 36)
    )
    ds["VWND_DIFF_10S (ASCAT - TAO) absolute"] = (
        ds["VWND (ASCAT) absolute"] - ds["VWND_10S (TAO)"].isel(TIME_DELTA_SEC = 36)
    )

    # Wave directional spread vector and its angle
    ds["VSD"] = np.sqrt(ds["VSDX"] ** 2 + ds["VSDY"] ** 2)
    vsd_dir = (np.rad2deg(np.arctan2(ds["VSDY"], ds["VSDX"])) + 360.0) % 360.0
    ds["VSD_DIR"] = vsd_dir
    ds["VSD_DIR - mean_WDIR_10N"] = angular_diff_deg(vsd_dir, ds["mean_WDIR_10N"].isel(TIME_DELTA_SEC = 36))
    ds["VSD_DIR - mean_WDIR_10S"] = angular_diff_deg(vsd_dir, ds["mean_WDIR_10S"].isel(TIME_DELTA_SEC = 36))

    # Ocean current magnitude and direction
    ds["OCN_CUR"] = np.sqrt(ds["uo"] ** 2 + ds["vo"] ** 2)
    ocn_dir = (np.rad2deg(np.arctan2(ds["vo"], ds["uo"])) + 360.0) % 360.0
    ds["OCN_CUR_DIR"] = ocn_dir
    ds["OCN_CUR_DIR - mean_WDIR_10N"] = angular_diff_deg(
        ocn_dir, ds["mean_WDIR_10N"].isel(TIME_DELTA_SEC = 36)
    )

    ds["OCN_CUR_DIR - mean_WDIR_10S"] = angular_diff_deg(
        ocn_dir, ds["mean_WDIR_10S"].isel(TIME_DELTA_SEC = 36)
    )

    # Various wave-mean wind direction differences
    for var in ["VMDR_WW", "VPED", "VMDR", "VMDR_SW1", "VMDR_SW2"]:
        if var in ds:
            ds[f"{var} - mean_WDIR_10N"] = angular_diff_deg(
                ds[var], ds["mean_WDIR_10N"].isel(TIME_DELTA_SEC = 36)
            )

    for var in ["VMDR_WW", "VPED", "VMDR", "VMDR_SW1", "VMDR_SW2"]:
        if var in ds:
            ds[f"{var} - mean_WDIR_10S"] = angular_diff_deg(
                ds[var], ds["mean_WDIR_10S"].isel(TIME_DELTA_SEC = 36)
            )

    # Model (nudged) winds vs mean observed WSPD/Wdir
    ds["model_dir - mean_WDIR_10N"] = angular_diff_deg(
        ds["model_dir"], ds["mean_WDIR_10N"].isel(TIME_DELTA_SEC = 36)
    )
    ds["model_speed - mean_WSPD_10N"] = (
        ds["model_speed"] - ds["mean_WSPD_10N"].isel(TIME_DELTA_SEC = 36)
    )

    ds["model_dir - mean_WDIR_10S"] = angular_diff_deg(
        ds["model_dir"], ds["mean_WDIR_10S"].isel(TIME_DELTA_SEC = 36)
    )
    ds["model_speed - mean_WSPD_10S"] = (
        ds["model_speed"] - ds["mean_WSPD_10S"].isel(TIME_DELTA_SEC = 36)
    )

    

    return ds
