#!/usr/bin/env python3
"""
Consolidate TRMM–TAO–GLORYS–WAVE–ERA5 SLP matchups across all TAO
locations into a single dataset, and compute a set of derived variables:

- Extract location-specific 1D time series at standard TAO heights/depths.
- Attach deployment indices per sample.
- Decode and apply rain-related satellite QC flags.
- Apply TAO QC filters to select "good" matchups.
- Compute wind direction / vector components and various differences:
    * TRMM vs TAO (scalar and vector)
    * Absolute TRMM winds (corrected by GLORYS currents)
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

from consolidate_utils_TRMM import (
    get_fileName_prefix,
    add_deployment_index,
    add_TRMM_variables,
    select_good_matchups_for_tseries,
    drop_nan_in_key_vars_for_tseries,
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

MATCH_DIR = ROOT_DIR / "BUOY_TIMESERIES_12HRS_at_TRMM_TAO_buoy_matchups"
MATCH_FORMAT = "BUOY_TIMESERIES_12HRS_at_TRMM_TAO_buoy_matchups"

DEP_ROOT = ROOT_DIR / "Buoy/TAO_data/extracted/WIND"
DEP_FORMAT = "deployments_WIND"

OUT_DIR = ROOT_DIR / "CONSOLIDATED"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_FNAME = (
    "All_TAO_locs_TRMM_TAO_12HRS_TSERIES_2hrMeanStdDev.nc"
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
    - Process TRMM ambiguity variables.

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
        Subset dataset defined on TRMM_TIME, ready for concatenation.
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
        dates = ds['TRMM_TIME'].to_numpy()
        
        # Create Boolean mask for time range
        mask = (dates >= startDate) & (dates < endDate)
        manual_drop = np.sum(mask)
        
        # Drop data within that time range
        ds = ds.sel(TRMM_TIME=~mask)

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
        "nearSurfRain", #(TRMM_TIME, nray) ;
        "e_SurfRain", #(TRMM_TIME, nray) ;
    	"rainAve", #(TRMM_TIME, nray, fakeDim8) ;
    	"rainFlag", #(TRMM_TIME, nray) ;
    	"rainType", #(TRMM_TIME, nray) ;
    	"rain", #(TRMM_TIME, nray, ncell1) ;
    	"Latitude", #(TRMM_TIME, nray) ;
    	"Longitude", #(TRMM_TIME, nray) ;
    ]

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

    # Drop vertical coordinates if they exist
    for drop_var in ["HEIGHT", "DEPTH"]:
        if drop_var in subds:
            subds = subds.drop_vars(drop_var)

    # --- Wave / GLORYS / ERA5 -------------------------------------------

    for var in era_vars:
        if var in ds:
            subds[var] = ds[var]

    # Statistics (already 1D in time)
    for var in stat_vars:
        if var in ds:
            subds[var] = ds[var]

    # LAT/LON as 1D arrays on TRMM_TIME
    nt = len(subds["TRMM_TIME"])
    subds["LATITUDE"] = xr.DataArray(lat * np.ones(nt, dtype=float), dims=["TRMM_TIME"])
    subds["LONGITUDE"] = xr.DataArray(lon_mod * np.ones(nt, dtype=float), dims=["TRMM_TIME"])

    # TAO time
    subds["TAO_TIME"] = ds["TAO_TIME"]

    # --- Add deployment index -------------------------------------------
    subds = add_deployment_index(subds, lat, lon, DEP_ROOT, DEP_FORMAT)

    # --- Add ambiguity diagnostics + satellite variables ----------------
    merged = add_TRMM_variables(ds, subds, sat_vars)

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

        # Turn TRMM_TIME into a global 'count' index
        TRMM_time = ds_loc["TRMM_TIME"].values
        ds_loc = ds_loc.rename({"TRMM_TIME": "count"})
        n_local = ds_loc.sizes["count"]

        ds_loc["count"] = xr.DataArray(
            np.arange(data_count, data_count + n_local), dims=["count"]
        )
        ds_loc["TRMM_TIME"] = xr.DataArray(TRMM_time, dims=["count"])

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
    for dv in ["HEIGHT", "DEPTH", "nray"]:
        if dv in all_ds:
            all_ds = all_ds.drop_vars(dv)

    # ---------------------------------------------------------------------
    # 3) Select good TAO/TRMM matchups (good TAO QC)
    # ---------------------------------------------------------------------
    good_ds = select_good_matchups_for_tseries(all_ds)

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
        "nearSurfRain",
        "e_SurfRain",
    ]
    good_ds = drop_nan_in_key_vars_for_tseries(good_ds, key_vars)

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
             
            "mean_U10N_x": "mean_UWND_10N",
            "mean_U10N_y": "mean_VWND_10N",
            "std_U10N_x": "std_UWND_10N",
            "std_U10N_y": "std_VWND_10N",
        }
    )

    # ---------------------------------------------------------------------
    # 6) Save final consolidated dataset
    # ---------------------------------------------------------------------
    out_path = OUT_DIR / OUT_FNAME
    good_ds.to_netcdf(out_path)
    print(f"Saved cleaned consolidated dataset to {out_path}")


if __name__ == "__main__":
    main()
