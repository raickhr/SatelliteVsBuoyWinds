#!/usr/bin/env python3
"""
Consolidate QuikSCAT–TAO–GLORYS–WAVE–ERA5 SLP matchups across all TAO
locations into a single dataset, and compute a set of derived variables:

- Extract location-specific 1D time series at standard TAO heights/depths.
- Attach deployment indices per sample.
- Decode and apply rain-related satellite QC flags.
- Apply TAO QC filters to select "good" matchups.
- Compute wind direction / vector components and various differences:
    * QuikSCAT vs TAO (scalar and vector)
    * Absolute QuikSCAT winds (corrected by GLORYS currents)
    * Wave/current vs mean wind direction angles
    * Model (nudge) winds vs observed winds

The final result is written to:

    ROOT_DIR / "CONSOLIDATED" / OUT_FNAME
"""

import os
from pathlib import Path

import numpy as np
import xarray as xr
import pandas as pd
from datetime import datetime, timedelta

from consolidate_utils import (
    get_fileName_prefix,
    add_deployment_index,
    add_ambiguity_diagnostics,
    compute_rain_mask_safe,
    select_good_matchups,
    drop_nan_in_key_vars,
    add_direction_diagnostics,
    add_difference_diagnostics,
)

# =============================================================================
# CONFIGURATION
# =============================================================================

LAT_LIST = [-9, -8, -5, -2, 0, 2, 5, 8, 9]
LON_LIST = [-95, -110, -125, -140, -155, -170, -180, 165]
TASKS = [(lat, lon) for lat in LAT_LIST for lon in LON_LIST]

ROOT_DIR = Path(
    "/srv/data2/srai_poseidon/srai_poseidon/observation/SatelliteVsBuoy/downloads"
)

MATCH_DIR = ROOT_DIR / "QuikSCAT_TAO_GLORYS_WAVE_matchups"
MATCH_FORMAT = "QuikSCAT_5pAVG_GLORYS_WAVE_FZ_AVG_10SWINDS_WIND_AIRT_SST_RH_2hrMeanStdDev"

DEP_ROOT = ROOT_DIR / "Buoy/TAO_data/extracted/WIND"
DEP_FORMAT = "deployments_WIND"

OUT_DIR = ROOT_DIR / "CONSOLIDATED"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_FNAME = (
    "All_TAO_locs_QuikSCAT_5pAVG_GLORYS_WAVE_10SWINDS_WIND_AIRT_SST_RH_2hrMeanStdDev.nc"
)


# =============================================================================
# MANUAL REMOVAL OF OBVIOUSLY BAD DATA
# =============================================================================

removeData = [{'loc': [-8, -180],
              'startDate': datetime(2009, 7, 1),
              'endDate':   datetime(2009, 12, 1)},
              
              {'loc': [-2, 165],
              'startDate': datetime(2007, 10, 1),
              'endDate':   datetime(2008, 4, 1)},
              
              {'loc': [-2, -95],
              'startDate': datetime(2005, 5, 1),
              'endDate':   datetime(2005, 8, 1)},
              
              {'loc': [2, -155],
              'startDate': datetime(2009, 5, 1),
              'endDate':   datetime(2009, 12, 1)},
              
              {'loc': [0, -140],
              'startDate': datetime(2009, 9, 1),
              'endDate':   datetime(2010, 1, 1)},
              
              {'loc': [2, -110],
              'startDate': datetime(2000, 4, 1),
              'endDate':   datetime(2000, 10, 1)},
              
              {'loc': [0, -110],
              'startDate': datetime(2001, 10, 1),
              'endDate':   datetime(2002, 1, 1)},
              
              {'loc': [-5, -110],
              'startDate': datetime(2006, 3, 1),
              'endDate':   datetime(2006, 5, 1)}]

remove_df = pd.DataFrame(removeData)

remove_df

# =============================================================================
# STEP 1b: SUBSETTING PER LOCATION
# =============================================================================


def get_location_subset(ds: xr.Dataset, lat: float, lon: float) -> xr.Dataset:
    """
    Extract a 1D time series subset at a given TAO location.

    Operations
    ----------
    - Select TAO variables at specific HEIGHT / DEPTH (winds, SST, AIRT, RH, U10).
    - Copy over wave, ocean (GLORYS) and ERA5 SLP variables (at nearest point).
    - Attach fixed LATITUDE / LONGITUDE arrays (per sample).
    - Add 'Deployment index' via deployment coverage files.
    - Process QuikSCAT ambiguity variables.

    Parameters
    ----------
    ds : xr.Dataset
        Full matchup dataset for this TAO location.
    lat : float
        Signed latitude.
    lon : float
        Signed longitude.

    Returns
    -------
    xr.Dataset
        Subset dataset defined on QS_TIME, ready for concatenation.
    """
    # Normalize longitude to [0, 360)
    lon_mod = (lon + 360.0) % 360.0

    # MANUAL REMOVAL OF DATA IN LOC
    manual_drop = 0
    if [lat, lon] in remove_df['loc'].tolist():
        print(f'MANUAL REMOVAL OF DATA IN LOC {lat} {lon}')
        # Find index of matching location
        rindx = remove_df.index[remove_df['loc'].apply(lambda x: x == [lat, lon])].tolist()[0]
        
        # Convert start and end dates to datetime64
        startDate = np.array(remove_df.loc[rindx, 'startDate'], dtype='datetime64[ns]')
        endDate = np.array(remove_df.loc[rindx, 'endDate'], dtype='datetime64[ns]')
        
        # Get time array from dataset
        dates = ds['QS_TIME'].to_numpy()
        
        # Create Boolean mask for time range
        mask = (dates >= startDate) & (dates < endDate)
        manual_drop = np.sum(mask)
        
        # Drop data within that time range
        ds = ds.sel(QS_TIME=~mask)

    subds = xr.Dataset()

    # --- Variable groups -------------------------------------------------
    wind_vars = [
        "WDIR",
        "WDIR_QC",
        "WDIR_DM",
        "WSPD",
        "WSPD_QC",
        "WSPD_DM",
        "UWND",
        "VWND",
    ]

    sst_vars = ["SST", "SST_QC", "SST_DM"]

    airt_vars = ["AIRT", "AIRT_QC", "AIRT_DM"]

    rh_vars = ["RELH", "RELH_QC", "RELH_DM"]

    u10_vars = ["WSPD_10N", "WSPD_10", "U10N_x", "U10N_y"]

    u10s_vars = ["WSPD_10S", "UWND_10S", "VWND_10S"]

    fz_vars = ["avg_UWND_10N", "avg_VWND_10N" , "avg_WSPD_10N", "avg_UWND_10S", "avg_VWND_10S" , "avg_WSPD_10S"]

    stat_vars = [
        "mean_WSPD",
        "std_WSPD",
        "mean_WSPD_10N",
        "std_WSPD_10N",
        "mean_U10N_x",
        "std_U10N_x",
        "mean_U10N_y",
        "std_U10N_y",
        "mean_WSPD_10S",
        "std_WSPD_10S",
        "mean_UWND_10S",
        "std_UWND_10S",
        "mean_VWND_10S",
        "std_VWND_10S",
        "mean_rho",
        "std_rho",
        "mean_cosWDIR",
        "std_cosWDIR",
        "mean_sinWDIR",
        "std_sinWDIR",
        "mean_SST",
        "std_SST",
        "mean_AIRT",
        "std_AIRT",
        "mean_SST - AIRT",
        "std_SST - AIRT",
        "mean_RELH",
        "std_RELH",
    ]

    sat_vars = [
        "retrieved_wind_speed",
        "retrieved_wind_direction",
        "rain_impact",
        "flags",
        "eflags",
        "nudge_wind_speed",
        "nudge_wind_direction",
        "retrieved_wind_speed_uncorrected",
        "cross_track_wind_speed_bias",
        "atmospheric_speed_bias",
        "wind_obj",
        "number_in_fore",
        "number_in_aft",
        "number_out_fore",
        "number_out_aft",
        "gmf_sst",
        "distance_from_coast",
        "exp_bias_wrt_oceanward_neighbors",
    ]

    sat_amb_vars = ["ambiguity_obj", "ambiguity_speed", "ambiguity_direction"]

    wave_vars = [
        "VHM0",
        "VHM0_SW1",
        "VHM0_SW2",
        "VHM0_WW",
        "VMDR",
        "VMDR_SW1",
        "VMDR_SW2",
        "VMDR_WW",
        "VPED",
        "VSDX",
        "VSDY",
        "VTM01_SW1",
        "VTM01_SW2",
        "VTM01_WW",
        "VTM02",
        "VTM10",
        "VTPK",
        "WAVE_TIME",
    ]

    ocean_vars = ["vo", "zos", "uo", "thetao", "so", "GLORYS_TIME"]

    era_vars = ["slp", "rho"]

    # --- TAO: select levels ----------------------------------------------
    for var in wind_vars:
        subds[var] = ds[var].sel(HEIGHT=4)

    for var in sst_vars:
        subds[var] = ds[var].sel(DEPTH=1)

    for var in airt_vars:
        subds[var] = ds[var].sel(HEIGHT=3)

    for var in rh_vars:
        subds[var] = ds[var].sel(HEIGHT=3)

    for var in u10_vars:
        subds[var] = ds[var].sel(HEIGHT=10)

    for var in u10s_vars:
        subds[var] = ds[var]

    for var in fz_vars:
        subds[var] = ds[var]

    # Drop vertical coordinates if they exist
    for drop_var in ["HEIGHT", "DEPTH"]:
        if drop_var in subds:
            subds = subds.drop_vars(drop_var)

    # --- Wave / GLORYS / ERA5 -------------------------------------------
    for var in wave_vars:
        if var in ds:
            if var != 'WAVE_TIME':
                subds[var] = ds[var].isel(WAVE_LAT=0, WAVE_LON=0)
            else:
                subds[var] = ds[var]

    for var in ocean_vars:
        if var in ds:
            if var != 'GLORYS_TIME':
                subds[var] = ds[var].isel(GLORYS_LAT=0, GLORYS_LON=0)
            else:
                subds[var] = ds[var]

    for var in era_vars:
        if var in ds:
            subds[var] = ds[var]

    # Statistics (already 1D in time)
    for var in stat_vars:
        if var in ds:
            subds[var] = ds[var]

    # LAT/LON as 1D arrays on QS_TIME
    nt = len(subds["QS_TIME"])
    subds["LATITUDE"] = xr.DataArray(lat * np.ones(nt, dtype=float), dims=["QS_TIME"])
    subds["LONGITUDE"] = xr.DataArray(lon_mod * np.ones(nt, dtype=float), dims=["QS_TIME"])

    # TAO time
    subds["TAO_TIME"] = ds["TAO_TIME"]

    # --- Add deployment index -------------------------------------------
    subds = add_deployment_index(subds, lat, lon, DEP_ROOT, DEP_FORMAT)

    # --- Add ambiguity diagnostics + satellite variables ----------------
    merged = add_ambiguity_diagnostics(ds, subds, sat_vars, sat_amb_vars)

    return merged, manual_drop


# =============================================================================
# MAIN
# =============================================================================


def main():
    # ---------------------------------------------------------------------
    # 1) Loop over locations, build concatenated dataset along 'count'
    # ---------------------------------------------------------------------
    all_ds = xr.Dataset()
    data_count = 0
    file_count = 0
    manual_drop = 0

    for lat, lon in TASKS:
        prefix = get_fileName_prefix(lon, lat)
        match_fname = MATCH_DIR / f"{prefix}_{MATCH_FORMAT}.nc"

        if not os.path.isfile(match_fname):
            continue

        print(f"Processing {prefix}")
        rds = xr.open_dataset(match_fname)
        ds_loc, m_drop = get_location_subset(rds, lat, lon)
        rds.close()

        # Turn QS_TIME into a global 'count' index
        qs_time = ds_loc["QS_TIME"].values
        ds_loc = ds_loc.rename({"QS_TIME": "count"})
        n_local = ds_loc.sizes["count"]

        ds_loc["count"] = xr.DataArray(
            np.arange(data_count, data_count + n_local), dims=["count"]
        )
        ds_loc["QS_TIME"] = xr.DataArray(qs_time, dims=["count"])

        data_count += n_local

        if file_count == 0:
            all_ds = ds_loc
        else:
            all_ds = xr.concat((all_ds, ds_loc), dim="count")
        file_count += 1
        manual_drop += m_drop

    print(f"VISIBLY BAD DATA manually dropped {manual_drop:d}")

    if file_count == 0:
        print("No matchup files found. Nothing to do.")
        return

    # Drop any leftover structural coordinates
    for dv in ["HEIGHT", "DEPTH", "cross_track"]:
        if dv in all_ds:
            all_ds = all_ds.drop_vars(dv)

    # ---------------------------------------------------------------------
    # 2) Separate rain-contaminated vs non-rain matchups
    # ---------------------------------------------------------------------
    all_ds = compute_rain_mask_safe(all_ds)

    # ---------------------------------------------------------------------
    # 3) Select good TAO/QuikSCAT matchups (no rain + good TAO QC)
    # ---------------------------------------------------------------------
    good_ds = select_good_matchups(all_ds)

    # ---------------------------------------------------------------------
    # 4) Drop samples with NaNs in key variables
    # ---------------------------------------------------------------------
    key_vars = [
        "WSPD",
        "WDIR",
        "SST",
        "RELH",
        "AIRT",
        
        "WSPD_10S",
        "UWND_10S",
        "VWND_10S",
        "rho",
        "slp",
        "mean_WSPD_10S",
        "mean_UWND_10S",
        "mean_VWND_10S",
        "std_WSPD_10S",
        "std_UWND_10S",
        "std_VWND_10S",
        
        "mean_WSPD",
        "mean_SST",
        "mean_RELH",
        "mean_AIRT",
        "mean_SST - AIRT",
        "std_WSPD",
        "std_SST",
        "std_RELH",
        "std_AIRT",
        "std_SST - AIRT",
        "std_cosWDIR",
        "std_sinWDIR",
        "std_U10N_x",
        "std_U10N_y",
        "retrieved_wind_speed",
        "retrieved_wind_direction",
        
        "avg_UWND_10N", 
        "avg_VWND_10N", 
        "avg_WSPD_10N", 
        "avg_UWND_10S", 
        "avg_VWND_10S", 
        "avg_WSPD_10S",
    ]
    good_ds = drop_nan_in_key_vars(good_ds, key_vars)

    # ---------------------------------------------------------------------
    # 5) Rename some variables to clearer names
    # ---------------------------------------------------------------------
    good_ds = good_ds.rename_vars(
        {
            "WSPD": "WSPD (TAO)",
            "WDIR": "WDIR (TAO)",
            "UWND": "UWND (TAO)",
            "VWND": "VWND (TAO)",
            
            "WSPD_10N": "WSPD_10N (TAO)",
            "WSPD_10": "WSPD_10 (TAO)",
            "U10N_x": "UWND_10N (TAO)",
            "U10N_y": "VWND_10N (TAO)",

            "WSPD_10S": "WSPD_10S (TAO)",
            "UWND_10S": "UWND_10S (TAO)",
            "VWND_10S": "VWND_10S (TAO)",
            
            "SST": "SST (TAO)",
            "RELH": "RELH (TAO)",
            "AIRT": "AIRT (TAO)",
            
            "retrieved_wind_speed": "WSPD_10S (QuikSCAT)",
            "retrieved_wind_direction": "WDIR (QuikSCAT)",
            
            "mean_U10N_x": "mean_UWND_10N",
            "mean_U10N_y": "mean_VWND_10N",
            "std_U10N_x": "std_UWND_10N",
            "std_U10N_y": "std_VWND_10N",
        }
    )

    # ---------------------------------------------------------------------
    # 6) Direction-related diagnostics
    # ---------------------------------------------------------------------
    good_ds = add_direction_diagnostics(good_ds)

    # ---------------------------------------------------------------------
    # 7) Difference-related diagnostics
    # ---------------------------------------------------------------------
    good_ds = add_difference_diagnostics(good_ds)

    # ---------------------------------------------------------------------
    # 8) Save final consolidated dataset
    # ---------------------------------------------------------------------
    out_path = OUT_DIR / OUT_FNAME
    good_ds.to_netcdf(out_path)
    print(f"Saved cleaned consolidated dataset to {out_path}")


if __name__ == "__main__":
    main()
