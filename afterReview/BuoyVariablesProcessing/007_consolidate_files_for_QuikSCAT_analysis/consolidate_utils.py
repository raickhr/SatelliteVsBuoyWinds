#!/usr/bin/env python3
"""
Utility functions for consolidating QuikSCAT–TAO–GLORYS–WAVE–ERA5 matchups.

This module provides:

- Filename / angular helpers.
- Deployment index handling.
- QuikSCAT ambiguity diagnostics.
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
# STEP 1a: DEPLOYMENT INDEX AND AMBIGUITY HELPERS
# =============================================================================


def add_deployment_index(
    subds: xr.Dataset,
    lat: float,
    lon: float,
    dep_root: Path,
    dep_format: str,
    time_var = "QS_TIME",
) -> xr.Dataset:
    """
    Add 'Deployment index' to subds based on deployment coverage files.

    Parameters
    ----------
    subds : xr.Dataset
        Subset dataset defined on QS_TIME.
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

    c = 1
    for i in range(1, len(start_dates)):
        mask = (subds[time_var] >= start_dates[i]) & (
            subds[time_var] <= end_dates[i]
        )
        dep_num[mask] = c
        c += 1

    subds["Deployment index"] = xr.DataArray(dep_num, dims=[time_var])
    return subds


def add_deployment_and_timeSeries_index(
    subds: xr.Dataset,
    lat: float,
    lon: float,
    dep_root: Path,
    dep_format: str,
    time_var = "QS_TIME",
) -> xr.Dataset:
    """
    Add 'Deployment and time series index' to subds based on deployment coverage files. Some time series have gaps if there is gap label changes

    Parameters
    ----------
    subds : xr.Dataset
        Subset dataset defined on QS_TIME.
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

    c = 1
    for i in range(1, len(start_dates)):
        mask = (subds[time_var] >= start_dates[i]) & (
            subds[time_var] <= end_dates[i]
        )
        dep_num[mask] = c
        c += 1

    subds["Deployment index"] = xr.DataArray(dep_num, dims=[time_var])
    return subds


def add_ambiguity_diagnostics(
    full_ds: xr.Dataset,
    subds: xr.Dataset,
    sat_vars,
    sat_amb_vars,
    time_var = "QS_TIME",
) -> xr.Dataset:
    """
    Process QuikSCAT ambiguity-related variables and merge into subds.

    Operations
    ----------
    - Extract satellite variables at cross_track=0.
    - Count number of non-NaN ambiguities for speed/direction.
    - Extract first 4 ambiguities along 'ambiguities' dimension as separate
      variables: ambiguity_speed_k, ambiguity_direction_k, ambiguity_obj_k.

    Parameters
    ----------
    full_ds : xr.Dataset
        Full matchup dataset for a single TAO location (with ambiguity dims).
    subds : xr.Dataset
        Subset dataset (TAO + wave + ocean + ERA5) defined on QS_TIME.
    sat_vars : list of str
        Satellite variables to carry over (retrieved speed, flags, etc.).
    sat_amb_vars : list of str
        Ambiguity variables in full_ds, with dims including 'ambiguities'.

    Returns
    -------
    xr.Dataset
        Merged dataset containing subds, sat_vars, and ambiguity diagnostics.
    """
    # Satellite main variables at first cross_track (assumed collocated)
    sat_ds = full_ds[sat_vars].isel(cross_track=0)

    # Count non-NaN ambiguities in speed / direction
    amb_speed = full_ds["ambiguity_speed"].isel(cross_track=0).to_numpy()
    num_amb_speed = np.sum(~np.isnan(amb_speed), axis=1)
    subds["num_ambiguities_speed"] = xr.DataArray(num_amb_speed, dims=[time_var])

    amb_direction = full_ds["ambiguity_direction"].isel(cross_track=0).to_numpy()
    num_amb_direction = np.sum(~np.isnan(amb_direction), axis=1)
    subds["num_ambiguities_direction"] = xr.DataArray(
        num_amb_direction, dims=[time_var]
    )

    # First 4 ambiguities as separate variables
    sat_amb_list = []
    for k in range(4):
        satk = full_ds[sat_amb_vars].isel(cross_track=0, ambiguities=k).drop_vars(
            ["ambiguities"]
        )
        satk = satk.rename_vars(
            {
                "ambiguity_speed": f"ambiguity_speed_{k}",
                "ambiguity_direction": f"ambiguity_direction_{k}",
                "ambiguity_obj": f"ambiguity_obj_{k}",
            }
        )
        sat_amb_list.append(satk)

    return xr.merge((subds, sat_ds, *sat_amb_list), compat="override")


# =============================================================================
# STEP 2: RAIN FLAGS AND QUALITY SELECTION (QuikSCAT)
# =============================================================================

def compute_rain_mask(ds_all: xr.Dataset, verbose: bool = True) -> xr.Dataset:
    """
    Decode QuikSCAT rain-related flags and add a 'rainFlag' variable (0/1).

    This function:
    - Reads the bit masks and meanings from `flags` and `eflags` attributes.
    - Identifies which bits are used to define rain contamination.
    - Prints a summary of all bits, marking those included in the rain mask.
    - Creates a boolean rain mask combining those bits and saves it as
      `rainFlag` (1 = rain-affected, 0 = no-rain).

    Bits used in the rain mask
    --------------------------
    Primary flags (`flags`):
      - "rain_impact_flag"
      - "rain_impact_flag_not_usable_flag"

    Extended flags (`eflags`):
      - "rainCorrectionApplied"
      - "significantRainCorrectionApplied"
      - "largeRainCorrectionApplied"

    Notes
    -----
    Bit positions are inferred from the `flag_masks` metadata, so this
    should remain correct even if the bit layout is reordered, as long
    as the meanings and masks are consistent.
    """

    # ------------------------------------------------------------------
    # 1) Decode metadata for primary flags
    # ------------------------------------------------------------------
    flag_meanings = ds_all.flags.flag_meanings.strip().split()
    flag_masks_str = ds_all.flags.flag_masks.split(",")
    flag_masks = np.array(
        [int(s.rstrip("s").strip()) for s in flag_masks_str],
        dtype=int,
    )

    # Convert each mask to a 16-bit binary string and record position of '1'
    flag_bin_strings = [f"{m:016b}" for m in flag_masks]
    flag_pos_dict = {
        meaning: bstr.find("1")
        for meaning, bstr in zip(flag_meanings, flag_bin_strings)
    }
    flag_dict = dict(zip(flag_meanings, flag_bin_strings))

    # ------------------------------------------------------------------
    # 2) Decode metadata for extended flags
    # ------------------------------------------------------------------
    eflag_meanings = ds_all.eflags.flag_meanings.strip().split()
    eflag_masks_str = ds_all.eflags.flag_masks.split(",")
    eflag_masks = np.array(
        [int(s.rstrip("s").strip()) for s in eflag_masks_str],
        dtype=int,
    )

    eflag_bin_strings = [f"{m:016b}" for m in eflag_masks]
    eflag_pos_dict = {
        meaning: bstr.find("1")
        for meaning, bstr in zip(eflag_meanings, eflag_bin_strings)
    }
    eflag_dict = dict(zip(eflag_meanings, eflag_bin_strings))

    # ------------------------------------------------------------------
    # 3) Define which bits we actually use for the rain mask
    # ------------------------------------------------------------------
    flags_to_use = [
        "rain_impact_flag",
        "rain_impact_flag_not_usable_flag",
    ]
    eflags_to_use = [
        "rain_correction_applied_flag",
        "significant_rain_correction_flag",
        "large_rain_correction_flag",
    ]

    # # Sanity check: make sure all requested flags exist
    # missing_flags = [name for name in flags_to_use if name not in flag_pos_dict]
    # missing_eflags = [name for name in eflags_to_use if name not in eflag_pos_dict]
    # if missing_flags or missing_eflags:
    #     raise ValueError(
    #         f"Missing required rain flags in metadata: "
    #         f"flags={missing_flags}, eflags={missing_eflags}"
    #     )

    # ------------------------------------------------------------------
    # 4) Build binary strings for each sample
    # ------------------------------------------------------------------
    flags_dummy = ds_all["flags"].to_numpy()
    flags_dummy[np.isnan(flags_dummy)] = 0
    flags_int = flags_dummy.astype(int)
    flags_bin = np.array([f"{val:016b}" for val in flags_int])

    eflags_dummy = ds_all["eflags"].to_numpy()
    eflags_dummy[np.isnan(eflags_dummy)] = 0
    eflags_int = eflags_dummy.astype(int)
    eflags_bin = np.array([f"{val:016b}" for val in eflags_int])

    # ------------------------------------------------------------------
    # 5) Extract the specific bits we care about and build rain_mask
    # ------------------------------------------------------------------
    n_samples = ds_all.sizes["count"]
    rain_mask = np.zeros(n_samples, dtype=bool)

    # Primary flags (flags)
    for key in flags_to_use:
        pos = flag_pos_dict[key]
        print(key, pos)
        if pos < 0:
            continue  # safety, shouldn't happen if masks are 1-bit
        mask = np.array([val[pos] == "1" for val in flags_bin], dtype=bool)
        rain_mask |= mask

    # Extended flags (eflags)
    for key in eflags_to_use:
        pos = eflag_pos_dict[key]
        print(key, pos)
        if pos < 0:
            continue
        mask = np.array([val[pos] == "1" for val in eflags_bin], dtype=bool)
        rain_mask |= mask

    # ------------------------------------------------------------------
    # 6) Print a human-readable summary
    # ------------------------------------------------------------------
    if verbose:
        print("\n=== QuikSCAT rain-mask configuration ===")

        # Primary flags table
        print("\nPrimary flags (variable 'flags'):")
        print(f"{'-'*45}-{'-'*18}--{'-----------'}")
        print(f"{'FLAG':45s} {'binary form':18s}  {'used?'}")
        print(f"{'-'*45}-{'-'*18}--{'-----------'}")
        for key, bstr in flag_dict.items():
            used = "YES" if key in flags_to_use else "no"
            print(f"{key:45s} {bstr:18s}  {used}")

        # Extended flags table
        print("\nExtended flags (variable 'eflags'):")
        print(f"{'-'*45}-{'-'*18}--{'-----------'}")
        print(f"{'EXTENDED FLAG':45s} {'binary form':18s}  {'used?'}")
        print(f"{'-'*45}-{'-'*18}--{'-----------'}")
        for key, bstr in eflag_dict.items():
            used = "YES" if key in eflags_to_use else "no"
            print(f"{key:45s} {bstr:18s}  {used}")

        n_total = rain_mask.size
        n_rain = np.count_nonzero(rain_mask)
        print(
            f"\nRain mask summary: {n_rain} / {n_total} samples "
            f"({100.0 * n_rain / n_total:.1f}%) flagged as rain-affected.\n"
        )

    # ------------------------------------------------------------------
    # 7) Attach rainFlag and return
    # ------------------------------------------------------------------
    ds_all["rainFlag"] = xr.DataArray(rain_mask.astype(int), dims=["count"])
    return ds_all

import numpy as np
import xarray as xr


def compute_rain_mask_safe(ds_all: xr.Dataset, verbose: bool = True) -> xr.Dataset:
    """
    Decode QuikSCAT rain-related flags and add a 'rainFlag' variable (0/1).

    This version is robust to files where:
    - ds_all["flags"] or ds_all["eflags"] are DataArray objects
    - flag metadata are stored in .attrs instead of direct attributes
    - flag metadata are missing entirely

    It uses the same rain-related labels as the original function.

    Rain bits used
    --------------
    Primary flags (`flags`):
      - rain_impact_flag
      - rain_impact_flag_not_usable_flag

    Extended flags (`eflags`):
      - rain_correction_applied_flag
      - significant_rain_correction_flag
      - large_rain_correction_flag
    """

    # ------------------------------------------------------------------
    # Helper: default known QuikSCAT definitions
    # ------------------------------------------------------------------
    default_flag_masks = {
        "adequate_sigma0_flag": 1,
        "adequate_azimuth_diversity_flag": 2,
        "poor_coastal_processing_flag": 32,
        "wind_retrieval_likely_corrupted_flag": 64,
        "coastal_flag": 128,
        "ice_edge_flag": 256,
        "winds_not_retrieved_flag": 512,
        "high_wind_speed_flag": 1024,
        "low_wind_speed_flag": 2048,
        "rain_impact_flag_not_usable_flag": 4096,
        "rain_impact_flag": 8192,
        "missing_look_flag": 16384,
    }

    default_eflag_masks = {
        "rain_correction_not_applied_flag": 1,
        "correction_produced_negative_spd_flag": 2,
        "all_ambiguities_contribute_to_nudging_flag": 4,
        "large_rain_correction_flag": 8,
        "coastal_processing_applied_flag": 16,
        "lake_winds_flag": 64,
        "rain_nearby_flag": 256,
        "ice_nearby_flag": 512,
        "significant_rain_correction_flag": 1024,
        "rain_correction_applied_flag": 2048,
        "wind_retrieval_possibly_corrupted_flag": 4096,
    }

    flags_to_use = [
        "rain_impact_flag",
        "rain_impact_flag_not_usable_flag",
    ]
    eflags_to_use = [
        "rain_correction_applied_flag",
        "significant_rain_correction_flag",
        "large_rain_correction_flag",
    ]

    # ------------------------------------------------------------------
    # Helper: read metadata from attrs if present, otherwise use defaults
    # ------------------------------------------------------------------
    def get_mask_dict(da: xr.DataArray, default_dict: dict, varname: str) -> dict:
        attrs = da.attrs if hasattr(da, "attrs") else {}

        meanings_raw = attrs.get("flag_meanings", None)
        masks_raw = attrs.get("flag_masks", None)

        if meanings_raw is None or masks_raw is None:
            if verbose:
                print(
                    f"[INFO] Using hard-coded default masks for '{varname}' "
                    f"because flag metadata are missing."
                )
            return default_dict.copy()

        # meanings: usually space-separated string
        if isinstance(meanings_raw, str):
            meanings = meanings_raw.strip().split()
        else:
            meanings = list(meanings_raw)

        # masks: may be comma-separated string, list, tuple, ndarray
        if isinstance(masks_raw, str):
            mask_tokens = [s.strip() for s in masks_raw.split(",")]
            masks = [int(s.rstrip("s").strip()) for s in mask_tokens if s.strip() != ""]
        else:
            masks = [int(x) for x in np.asarray(masks_raw).ravel()]

        if len(meanings) != len(masks):
            raise ValueError(
                f"Metadata length mismatch for '{varname}': "
                f"{len(meanings)} meanings vs {len(masks)} masks."
            )

        return dict(zip(meanings, masks))

    # ------------------------------------------------------------------
    # Helper: pretty binary strings for display
    # ------------------------------------------------------------------
    def to_bin_dict(mask_dict: dict) -> dict:
        return {k: f"{int(v):016b}" for k, v in mask_dict.items()}

    # ------------------------------------------------------------------
    # Helper: apply bit masks numerically, not via string indexing
    # ------------------------------------------------------------------
    def build_mask(values: np.ndarray, mask_dict: dict, keys_to_use: list) -> np.ndarray:
        values = np.asarray(values)
        if np.issubdtype(values.dtype, np.floating):
            values = np.where(np.isnan(values), 0, values)
        values = values.astype(np.int64)

        out = np.zeros(values.shape, dtype=bool)
        for key in keys_to_use:
            if key not in mask_dict:
                if verbose:
                    print(f"[WARN] Flag '{key}' not found in metadata/default mapping; skipping.")
                continue
            bitmask = int(mask_dict[key])
            out |= (values & bitmask) != 0
        return out

    # ------------------------------------------------------------------
    # 1) Get DataArrays
    # ------------------------------------------------------------------
    if "flags" not in ds_all:
        raise KeyError("Dataset does not contain variable 'flags'.")
    if "eflags" not in ds_all:
        raise KeyError("Dataset does not contain variable 'eflags'.")

    flags_da = ds_all["flags"]
    eflags_da = ds_all["eflags"]

    # ------------------------------------------------------------------
    # 2) Read metadata or use defaults
    # ------------------------------------------------------------------
    flag_mask_dict = get_mask_dict(flags_da, default_flag_masks, "flags")
    eflag_mask_dict = get_mask_dict(eflags_da, default_eflag_masks, "eflags")

    flag_bin_dict = to_bin_dict(flag_mask_dict)
    eflag_bin_dict = to_bin_dict(eflag_mask_dict)

    # ------------------------------------------------------------------
    # 3) Build rain mask
    # ------------------------------------------------------------------
    flags_values = flags_da.to_numpy()
    eflags_values = eflags_da.to_numpy()

    rain_mask = build_mask(flags_values, flag_mask_dict, flags_to_use)
    rain_mask |= build_mask(eflags_values, eflag_mask_dict, eflags_to_use)

    # ------------------------------------------------------------------
    # 4) Print summary
    # ------------------------------------------------------------------
    if verbose:
        print("\n=== QuikSCAT rain-mask configuration ===")

        print("\nPrimary flags (variable 'flags'):")
        print(f"{'-'*45}-{'-'*18}--{'-----------'}")
        print(f"{'FLAG':45s} {'binary form':18s}  {'used?'}")
        print(f"{'-'*45}-{'-'*18}--{'-----------'}")
        for key, mask in flag_mask_dict.items():
            used = "YES" if key in flags_to_use else "no"
            print(f"{key:45s} {flag_bin_dict[key]:18s}  {used}")

        print("\nExtended flags (variable 'eflags'):")
        print(f"{'-'*45}-{'-'*18}--{'-----------'}")
        print(f"{'EXTENDED FLAG':45s} {'binary form':18s}  {'used?'}")
        print(f"{'-'*45}-{'-'*18}--{'-----------'}")
        for key, mask in eflag_mask_dict.items():
            used = "YES" if key in eflags_to_use else "no"
            print(f"{key:45s} {eflag_bin_dict[key]:18s}  {used}")

        n_total = rain_mask.size
        n_rain = np.count_nonzero(rain_mask)
        frac = 100.0 * n_rain / n_total if n_total > 0 else np.nan
        print(
            f"\nRain mask summary: {n_rain} / {n_total} samples "
            f"({frac:.1f}%) flagged as rain-affected.\n"
        )

    # ------------------------------------------------------------------
    # 5) Attach rainFlag using same dims/coords as flags variable
    # ------------------------------------------------------------------
    ds_all = ds_all.copy()
    ds_all["rainFlag"] = xr.DataArray(
        rain_mask.astype(np.int8),
        dims=flags_da.dims,
        coords=flags_da.coords,
        attrs={
            "long_name": "QuikSCAT rain contamination flag",
            "description": "1 = rain-affected, 0 = not rain-affected",
        },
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

    - Rotate QuikSCAT direction to 0=East, 90=North.
    - Compute QuikSCAT 10 m components (U10N, V10N).
    - Compute absolute QuikSCAT winds by adding GLORYS currents.
    - Compute absolute QuikSCAT wind direction (signed, -180..180).
    - Compute vector-mean 10 m wind direction from mean_UWND_10N / mean_VWND_10N.
    """
    # Rotate QuikSCAT WDIR into (0 east, 90 north) convention
    ds["WDIR (QuikSCAT)"] = (-(ds["WDIR (QuikSCAT)"] - 90.0) + 360.0) % 360.0

    # 10 m QS components
    ds["UWND_10S (QuikSCAT)"] = ds["WSPD_10S (QuikSCAT)"] * np.cos(
        np.deg2rad(ds["WDIR (QuikSCAT)"])
    )
    ds["VWND_10S (QuikSCAT)"] = ds["WSPD_10S (QuikSCAT)"] * np.sin(
        np.deg2rad(ds["WDIR (QuikSCAT)"])
    )

    # Absolute QS wind (add GLORYS currents)
    ds["UWND (QuikSCAT) absolute"] = ds["UWND_10S (QuikSCAT)"] + ds["uo"]
    ds["VWND (QuikSCAT) absolute"] = ds["VWND_10S (QuikSCAT)"] + ds["vo"]

    abs_dir_qs = np.rad2deg(
        np.arctan2(ds["VWND (QuikSCAT) absolute"], ds["UWND (QuikSCAT) absolute"])
    )
    abs_dir_qs = (abs_dir_qs + 360.0) % 360.0
    abs_dir_qs = xr.where(abs_dir_qs > 180.0, abs_dir_qs - 360.0, abs_dir_qs)
    ds["WDIR (QuikSCAT) absolute"] = abs_dir_qs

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

    - Scalar speed difference (QuikSCAT - TAO) at 10 m.
    - Zonal/meridional component differences (QuikSCAT - TAO).
    - Direction differences (raw and absolute QS) vs TAO.
    - Wave spectrum directions and GLORYS currents vs mean wind direction.
    - Model (nudged) winds vs mean observed winds.
    """
    ds["WSPD_DIFF_10N (QuikSCAT - TAO)"] = (
        ds["WSPD_10S (QuikSCAT)"] - ds["WSPD_10N (TAO)"]
    )

    ds["WSPD_DIFF_10S (QuikSCAT - TAO)"] = (
        ds["WSPD_10S (QuikSCAT)"] - ds["WSPD_10S (TAO)"]
    )

    # Direction difference (raw QuikSCAT vs TAO)
    dir_diff = angular_diff_deg(ds["WDIR (QuikSCAT)"], ds["WDIR (TAO)"])
    ds["WDIR_DIFF (QuikSCAT - TAO)"] = dir_diff
    ds["cos(WDIR_DIFF (QuikSCAT - TAO))"] = np.cos(np.deg2rad(dir_diff))
    ds["sin(WDIR_DIFF (QuikSCAT - TAO))"] = np.sin(np.deg2rad(dir_diff))

    # Component differences
    ds["UWND_DIFF_10N (QuikSCAT - TAO)"] = (
        ds["UWND_10S (QuikSCAT)"] - ds["UWND_10N (TAO)"]
    )
    ds["VWND_DIFF_10N (QuikSCAT - TAO)"] = (
        ds["VWND_10S (QuikSCAT)"] - ds["VWND_10N (TAO)"]
    )

    ds["UWND_DIFF_10S (QuikSCAT - TAO)"] = (
        ds["UWND_10S (QuikSCAT)"] - ds["UWND_10S (TAO)"]
    )
    ds["VWND_DIFF_10S (QuikSCAT - TAO)"] = (
        ds["VWND_10S (QuikSCAT)"] - ds["VWND_10S (TAO)"]
    )

    # Direction difference using absolute QS winds
    dir_diff_abs = angular_diff_deg(ds["WDIR (QuikSCAT) absolute"], ds["WDIR (TAO)"])
    ds["WDIR_DIFF (QuikSCAT - TAO) absolute"] = dir_diff_abs
    ds["cos(WDIR_DIFF (QuikSCAT - TAO)) absolute"] = np.cos(
        np.deg2rad(dir_diff_abs)
    )
    ds["sin(WDIR_DIFF (QuikSCAT - TAO)) absolute"] = np.sin(
        np.deg2rad(dir_diff_abs)
    )

    ds["UWND_DIFF_10N (QuikSCAT - TAO) absolute"] = (
        ds["UWND (QuikSCAT) absolute"] - ds["UWND_10N (TAO)"]
    )
    ds["VWND_DIFF_10N (QuikSCAT - TAO) absolute"] = (
        ds["VWND (QuikSCAT) absolute"] - ds["VWND_10N (TAO)"]
    )

    ds["UWND_DIFF_10S (QuikSCAT - TAO) absolute"] = (
        ds["UWND (QuikSCAT) absolute"] - ds["UWND_10S (TAO)"]
    )
    ds["VWND_DIFF_10S (QuikSCAT - TAO) absolute"] = (
        ds["VWND (QuikSCAT) absolute"] - ds["VWND_10S (TAO)"]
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
    ds = ds.rename_vars(
        {
            "nudge_wind_speed": "model_speed",
            "nudge_wind_direction": "model_dir",
        }
    )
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

    - Scalar speed difference (QuikSCAT - TAO) at 10 m.
    - Zonal/meridional component differences (QuikSCAT - TAO).
    - Direction differences (raw and absolute QS) vs TAO.
    - Wave spectrum directions and GLORYS currents vs mean wind direction.
    - Model (nudged) winds vs mean observed winds.
    """
    ds["WSPD_DIFF_10N (QuikSCAT - TAO)"] = (
        ds["WSPD_10S (QuikSCAT)"] - ds["WSPD_10N (TAO)"].isel(TIME_DELTA_SEC = 36)
    )

    ds["WSPD_DIFF_10S (QuikSCAT - TAO)"] = (
        ds["WSPD_10S (QuikSCAT)"] - ds["WSPD_10S (TAO)"].isel(TIME_DELTA_SEC = 36)
    )

    # Direction difference (raw QuikSCAT vs TAO)
    dir_diff = angular_diff_deg(ds["WDIR (QuikSCAT)"], ds["WDIR (TAO)"].isel(TIME_DELTA_SEC = 36))
    ds["WDIR_DIFF (QuikSCAT - TAO)"] = dir_diff
    ds["cos(WDIR_DIFF (QuikSCAT - TAO))"] = np.cos(np.deg2rad(dir_diff))
    ds["sin(WDIR_DIFF (QuikSCAT - TAO))"] = np.sin(np.deg2rad(dir_diff))

    # Component differences
    ds["UWND_DIFF_10N (QuikSCAT - TAO)"] = (
        ds["UWND_10S (QuikSCAT)"] - ds["UWND_10N (TAO)"].isel(TIME_DELTA_SEC = 36)
    )
    ds["VWND_DIFF_10N (QuikSCAT - TAO)"] = (
        ds["VWND_10S (QuikSCAT)"] - ds["VWND_10N (TAO)"].isel(TIME_DELTA_SEC = 36)
    )

    ds["UWND_DIFF_10S (QuikSCAT - TAO)"] = (
        ds["UWND_10S (QuikSCAT)"] - ds["UWND_10S (TAO)"].isel(TIME_DELTA_SEC = 36)
    )
    ds["VWND_DIFF_10S (QuikSCAT - TAO)"] = (
        ds["VWND_10S (QuikSCAT)"] - ds["VWND_10S (TAO)"].isel(TIME_DELTA_SEC = 36)
    )

    # Direction difference using absolute QS winds
    dir_diff_abs = angular_diff_deg(ds["WDIR (QuikSCAT) absolute"], ds["WDIR (TAO)"].isel(TIME_DELTA_SEC = 36))
    ds["WDIR_DIFF (QuikSCAT - TAO) absolute"] = dir_diff_abs
    ds["cos(WDIR_DIFF (QuikSCAT - TAO)) absolute"] = np.cos(
        np.deg2rad(dir_diff_abs)
    )
    ds["sin(WDIR_DIFF (QuikSCAT - TAO)) absolute"] = np.sin(
        np.deg2rad(dir_diff_abs)
    )

    ds["UWND_DIFF_10N (QuikSCAT - TAO) absolute"] = (
        ds["UWND (QuikSCAT) absolute"] - ds["UWND_10N (TAO)"].isel(TIME_DELTA_SEC = 36)
    )
    ds["VWND_DIFF_10N (QuikSCAT - TAO) absolute"] = (
        ds["VWND (QuikSCAT) absolute"] - ds["VWND_10N (TAO)"].isel(TIME_DELTA_SEC = 36)
    )

    ds["UWND_DIFF_10S (QuikSCAT - TAO) absolute"] = (
        ds["UWND (QuikSCAT) absolute"] - ds["UWND_10S (TAO)"].isel(TIME_DELTA_SEC = 36)
    )
    ds["VWND_DIFF_10S (QuikSCAT - TAO) absolute"] = (
        ds["VWND (QuikSCAT) absolute"] - ds["VWND_10S (TAO)"].isel(TIME_DELTA_SEC = 36)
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
    ds = ds.rename_vars(
        {
            "nudge_wind_speed": "model_speed",
            "nudge_wind_direction": "model_dir",
        }
    )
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
