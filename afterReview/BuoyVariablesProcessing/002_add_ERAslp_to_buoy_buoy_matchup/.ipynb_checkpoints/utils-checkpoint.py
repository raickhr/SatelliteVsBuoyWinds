import sys
from datetime import datetime
import numpy as np
import pandas as pd
import xarray as xr
from scipy.interpolate import interp1d

from mpi4py import MPI

# MPI rank for logging
_comm = MPI.COMM_WORLD
_rank = _comm.Get_rank()


# ============== LOGGING ==========================
def log(msg, level="INFO", location=""):
    """
    Lightweight rank-aware logger with colored level tags.

    Parameters
    ----------
    msg : str
        Message to print.
    level : {'INFO', 'OK', 'WARN', 'ERR'}
        Logging level for coloring / emphasis.
    location : str
        Optional location tag, e.g. '09S_095W'.
    """
    colors = {
        "INFO": "\033[94m",
        "OK": "\033[92m",
        "WARN": "\033[93m",
        "ERR": "\033[91m",
    }
    prefix = f"[Rank {_rank}]"
    if location:
        prefix += f" [{location}]"
    prefix += f" {colors.get(level, '')}[{level}]"
    endc = "\033[0m"
    print(f"{prefix} {msg}{endc}")
    sys.stdout.flush()


# ============== DATETIME ==========================
def convert_to_datetime(ds: xr.Dataset, time_var: str = "TIME") -> xr.Dataset:
    """
    Convert a time coordinate/variable in a Dataset to datetime64[ns].

    Uses pandas for robust parsing and then converts to numpy datetime64.
    This keeps xarray happy and ensures consistent time math.

    Parameters
    ----------
    ds : xr.Dataset
        Input dataset.
    time_var : str, optional
        Name of the time coordinate/variable to convert (default 'TIME').

    Returns
    -------
    xr.Dataset
        Dataset with `time_var` converted to datetime64[ns].
    """
    if time_var not in ds:
        log(f"time variable '{time_var}' not found; skipping conversion.", level="WARN")
        return ds

    try:
        times = pd.to_datetime(ds[time_var].to_numpy())
        dummy = np.array(
            [datetime(*dt.timetuple()[:6]) for dt in times],
            dtype="datetime64[ns]",
        )
        ds[time_var] = xr.DataArray(dummy, dims=[time_var])
        return ds
    except Exception as e:
        log(f"Failed to convert {time_var} to datetime: {e}", level="ERR")
        raise


# ============== FORMAT COORDINATE ==========================
def format_coord(lat: float, lon: float) -> str:
    """
    Format latitude and longitude into a TAO-style string: '09S_095W'.

    Parameters
    ----------
    lat : float
        Latitude in degrees (negative for south).
    lon : float
        Longitude in degrees (negative for west).

    Returns
    -------
    str
        Formatted coordinate string, e.g. '09S_095W'.
    """
    lat_unit = "S" if lat < 0 else "N"
    lon_unit = "W" if lon < 0 else "E"
    lat_deg = int(abs(lat))
    lon_deg = int(abs(lon))
    return f"{lat_deg:02d}{lat_unit}_{lon_deg:03d}{lon_unit}"


# ============== INTERPOLATE SLP ==========================
def interpolate_era5slp_to_matchups(
    ds_matchups: xr.Dataset,
    ds_era5: xr.Dataset,
    coord_str: str,
    era5_time_var: str = "time",
    era5_lat_var: str = "latitude",
    era5_lon_var: str = "longitude",
) -> xr.Dataset:
    """
    Interpolate ERA5 sea-level pressure (SLP) in time to TIME in a
    TAO matchup dataset, using 2nd-order (quadratic) interpolation.

    The ERA5 SLP field is assumed to be hourly and defined on a regular
    time axis, while the matchup times TIME are irregular.

    Steps
    -----
    1. Rename ERA5 time/lat/lon coordinates to standard names
       ('ERA5_TIME', 'ERA5_LAT', 'ERA5_LON').
    2. Extract the SLP time series at a single ERA5 grid point
       (currently isel(ERA5_LAT=0, ERA5_LON=0)).
    3. Convert both ERA5 times and TIME to seconds since epoch.
    4. Build a 1D quadratic interpolant in time with SciPy's interp1d.
    5. Evaluate the interpolant at all TIME points.
    6. Attach the interpolated SLP as variable 'slp' on ds_matchups.

    Parameters
    ----------
    ds_matchups : xr.Dataset
        Dataset containing the matchup time coordinate 'TIME'.
    ds_era5 : xr.Dataset
        ERA5 dataset with 'sp' (surface pressure) and time coordinate.
    coord_str : str
        Location string used for logging (e.g., '09S_095W').
    era5_time_var, era5_lat_var, era5_lon_var : str
        Coordinate names in ds_era5 (defaults: 'time', 'latitude', 'longitude').

    Returns
    -------
    xr.Dataset
        The input ds_matchups, augmented with a new variable 'slp'
        defined on TIME (in Pa).
    """
    if "TIME" not in ds_matchups:
        log("TIME coordinate missing in ds_matchups; cannot interpolate SLP.",
            level="ERR", location=coord_str)
        return ds_matchups

    if era5_time_var not in ds_era5:
        log(f"ERA5 time variable '{era5_time_var}' not found; cannot interpolate SLP.",
            level="ERR", location=coord_str)
        return ds_matchups

    if "sp" not in ds_era5:
        log("ERA5 variable 'sp' (surface pressure) not found; cannot interpolate SLP.",
            level="ERR", location=coord_str)
        return ds_matchups

    # Standardize coordinate names for ERA5
    ds_era5 = ds_era5.rename(
        {
            era5_time_var: "ERA5_TIME",
            era5_lat_var: "ERA5_LAT",
            era5_lon_var: "ERA5_LON",
        }
    )

    # Extract base time arrays
    time_matchups = ds_matchups["TIME"].to_numpy()
    time_era5 = ds_era5["ERA5_TIME"].to_numpy()

    if len(time_era5) == 0 or len(time_matchups) == 0:
        log(
            "Empty time array in matchups or ERA5; skipping SLP interpolation.",
            level="WARN",
            location=coord_str,
        )
        return ds_matchups

    # Convert times to seconds since epoch for interp1d
    epoch = np.datetime64("1970-01-01T00:00:00")

    t_era5_sec = (time_era5 - epoch) / np.timedelta64(1, "s")
    t_match_sec = (time_matchups - epoch) / np.timedelta64(1, "s")

    # Extract SLP at one grid point (index 0,0; adjust as desired)
    era5_slp = ds_era5["sp"].isel(ERA5_LAT=0, ERA5_LON=0).values

    if era5_slp.shape[0] != t_era5_sec.shape[0]:
        raise ValueError(
            f"ERA5 SLP time dimension ({era5_slp.shape[0]}) does not "
            f"match ERA5_TIME length ({t_era5_sec.shape[0]}) at {coord_str}."
        )

    # Quadratic interpolant in time
    slp_interp_fun = interp1d(
        t_era5_sec,
        era5_slp,
        kind="quadratic",
        bounds_error=False,
        fill_value=np.nan,
    )

    # Evaluate at matchup times
    era5_slp_match = slp_interp_fun(t_match_sec)

    # Attach as an xarray DataArray aligned with TIME
    era5_slp_da = xr.DataArray(
        era5_slp_match,
        dims=["TIME"],
        coords={"TIME": ds_matchups["TIME"]},
        attrs={
            "long_name": "ERA5 sea-level pressure, quadratic interpolation to TIME",
            "units": "Pa",
        },
    )

    ds_matchups["slp"] = era5_slp_da

    return ds_matchups


# ============== DENSITY & STRESS-EQUIVALENT WINDS ==========================
def calculate_density_stressEqWinds(ds_matchup: xr.Dataset) -> xr.Dataset:
    """
    Compute air density and stress-equivalent 10 m winds using ERA5 SLP
    and collocated AIRT / RELH / WSPD_10N.

    Uses Magnus–Tetens approximation for saturation vapor pressure.

    Required fields
    ---------------
    - ds_matchup['slp']                 : ERA5 surface pressure (Pa)
    - ds_matchup['AIRT'].sel(HEIGHT=3) : air temperature in degC at 3 m
    - ds_matchup['RELH'].sel(HEIGHT=3) : relative humidity in %
    - ds_matchup['WSPD_10N'].sel(HEIGHT=10) : neutral 10 m wind speed (m/s)

    New outputs
    -----------
    - ds_matchup['rho']      : air density (kg m^-3)
    - ds_matchup['WSPD_10S'] : stress-equivalent 10 m wind speed (m/s)
    """
    required = ["slp", "AIRT", "RELH", "WSPD_10N"]
    missing = [v for v in required if v not in ds_matchup]
    if missing:
        log(
            f"Missing required variables for density/stressEqWinds: {missing}",
            level="ERR",
        )
        return ds_matchup

    # Extract arrays
    slp_pa = ds_matchup["slp"].values  # Pa

    airt_da = ds_matchup["AIRT"]
    relh_da = ds_matchup["RELH"]
    wspd10n_da = ds_matchup["WSPD_10N"]

    try:
        airt_C = airt_da.sel(HEIGHT=3).values
        relh_percent = relh_da.sel(HEIGHT=3).values
        wspd10n = wspd10n_da.sel(HEIGHT=10).values
    except Exception as e:
        log(
            f"Error selecting HEIGHT levels (3 m for AIRT/RELH, 10 m for WSPD_10N): {e}",
            level="ERR",
        )
        return ds_matchup

    # Ensure shapes are consistent
    if not (slp_pa.shape == airt_C.shape == relh_percent.shape == wspd10n.shape):
        log(
            "Shape mismatch among slp, AIRT(3 m), RELH(3 m), WSPD_10N(10 m); "
            "cannot safely compute density.",
            level="ERR",
        )
        return ds_matchup

    # Build a "valid input" mask: all finite and T > 0 K
    airt_K = airt_C + 273.15
    valid = (
        np.isfinite(slp_pa)
        & np.isfinite(airt_C)
        & np.isfinite(relh_percent)
        & np.isfinite(wspd10n)
        & (airt_K > 0.0)
    )

    o_valid = valid = (
        np.isfinite(airt_C)
        & np.isfinite(relh_percent)
        & np.isfinite(wspd10n)
        & (airt_K > 0.0)
    )

    log(f"{np.sum(valid)} valids usiing all variable, {np.sum(o_valid)} valids using buoy variables",
        level="WARN",
    )
    

    # Initialize outputs with NaN
    rho = np.full_like(slp_pa, np.nan, dtype=float)
    wspd10s = np.full_like(slp_pa, np.nan, dtype=float)

    if not np.any(valid):
        log(
            "No valid samples for density/stressEqWinds (all inputs NaN or T<=0).",
            level="WARN",
        )
    else:
        # Work only on valid subset to avoid warnings
        slp_v = slp_pa[valid]
        T_C_v = airt_C[valid]
        T_K_v = airt_K[valid]
        rh_v = relh_percent[valid]
        wspd10n_v = wspd10n[valid]

        # Magnus–Tetens: saturation vapour pressure in hPa
        exp_val = (7.5 * T_C_v) / (T_C_v + 237.3)
        p_sat_hpa = 6.1078 * np.power(10.0, exp_val)
        p_sat_pa = p_sat_hpa * 100.0  # Pa

        # Vapour pressure (Pa)
        relh_frac = np.clip(rh_v * 0.01, 0.0, 1.0)
        p_v = relh_frac * p_sat_pa

        # Dry air pressure (Pa)
        p_d = slp_v - p_v

        # Air density
        with np.errstate(divide="ignore", invalid="ignore"):
            rho_v = p_d / (287.05 * T_K_v) + p_v / (461.5 * T_K_v)

        # Reference density
        rho0 = 1.225  # kg/m^3

        # Only accept physically reasonable densities; else leave NaN
        phys_mask = np.isfinite(rho_v) & (rho_v > 0.0) & (rho_v < 3.0)
        bad_phys = np.count_nonzero(~phys_mask)
        if bad_phys > 0:
            log(
                f"{bad_phys} samples with non-physical rho (<=0 or >3 kg/m^3) "
                "set to NaN.",
                level="WARN",
            )

        # Fill rho for good physics
        rho[valid] = np.where(phys_mask, rho_v, np.nan)

        # Compute stress-equivalent winds only where rho is finite
        good_rho = np.isfinite(rho_v) & phys_mask
        ratio = np.zeros_like(rho_v)
        ratio[good_rho] = rho_v[good_rho] / rho0

        with np.errstate(invalid="ignore"):
            wspd10s_v = np.sqrt(np.maximum(ratio, 0.0)) * wspd10n_v

        # Copy into full arrays where valid & good physics
        wspd10s[valid] = np.where(phys_mask, wspd10s_v, np.nan)

    time_coord = ds_matchup["TIME"]

    rho_da = xr.DataArray(
        rho,
        dims=["TIME"],
        coords={"TIME": time_coord},
        attrs={
            "long_name": "air density",
            "units": "kg m^-3",
            "formula": "Magnus-Tetens approximation + ideal gas; NaN where inputs invalid",
        },
    )

    wspd10s_da = xr.DataArray(
        wspd10s,
        dims=["TIME"],
        coords={"TIME": time_coord},
        attrs={
            "long_name": "stress-equivalent neutral 10 m wind speed",
            "units": "m s^-1",
            "formula": "sqrt(rho/rho0) * WSPD_10N; NaN where rho invalid",
            "rho0": 1.225,
        },
    )

    n_total = rho.size
    n_rho_nan = np.count_nonzero(~np.isfinite(rho))
    n_wspd_nan = np.count_nonzero(~np.isfinite(wspd10s))

    log(
        f"density/stressEqWinds: rho NaN in {n_rho_nan}/{n_total} samples "
        f"({100.0 * n_rho_nan / n_total:.1f}%), "
        f"WSPD_10S NaN in {n_wspd_nan}/{n_total} samples "
        f"({100.0 * n_wspd_nan / n_total:.1f}%).",
        level="INFO",
    )

    ds_matchup["rho"] = rho_da
    ds_matchup["WSPD_10S"] = wspd10s_da

    return ds_matchup

