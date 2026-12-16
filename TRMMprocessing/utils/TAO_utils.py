# TAO_utils.py
"""
Utility functions for working with TAO buoy and collocated satellite data.

Contents
--------
- remove_duplicate_in_time : drop duplicate timestamps in a time coordinate
- converttoDatetimeList    : ensure a 1D time coordinate is Python datetime
- get_fileName_prefix      : build a standardized TAO location prefix
- parse_prefix             : extract lat/lon from filenames and return prefix
"""

from __future__ import annotations

import re
from pathlib import Path
from datetime import datetime
from typing import Tuple

import numpy as np
import pandas as pd
import xarray as xr


def remove_duplicate_in_time(
    ds: xr.Dataset,
    timevar: str = "TIME",
) -> xr.Dataset:
    """
    Remove duplicate timestamps along a given time coordinate.

    Parameters
    ----------
    ds : xr.Dataset
        Input dataset with a time coordinate.
    timevar : str, optional
        Name of the time coordinate (default 'TIME').

    Returns
    -------
    xr.Dataset
        Dataset with duplicate timestamps removed. The first occurrence
        of each timestamp is kept.

    Notes
    -----
    This uses the pandas index attached to `timevar`:

        ds.sel(TIME=~ds.indexes[timevar].duplicated())
    """
    if timevar not in ds.indexes:
        raise KeyError(
            f"timevar '{timevar}' not found in ds.indexes. "
            f"Available index coordinates: {list(ds.indexes.keys())}"
        )

    return ds.sel({timevar: ~ds.indexes[timevar].duplicated()})


def converttoDatetimeList(
    ds: xr.Dataset,
    timeVar: str = "TIME",
    outVar: str | None = "TIME",
) -> xr.Dataset:
    """
    Convert a time-like variable to a 1D array of Python datetime objects.

    This is useful when some downstream code (e.g., custom matching logic)
    expects `datetime.datetime` rather than plain NumPy `datetime64`.

    Parameters
    ----------
    ds : xr.Dataset
        Input dataset containing a time-like variable.
    timeVar : str, optional
        Name of the variable/coordinate holding the raw time values.
        Examples: 'TIME', 'time'. Default is 'TIME'.
    outVar : str or None, optional
        Name of the output coordinate to write the converted datetimes to.
        Default is 'TIME', which reproduces your original behavior:

            converttoDatetimeList(ds) -> ds['TIME'] is overwritten
            converttoDatetimeList(ds, timeVar='time') -> ds['TIME']
                is created from 'time'.

        If `outVar` is None, the converted datetimes are written back
        into `timeVar` itself:

            converttoDatetimeList(ds, timeVar='time', outVar=None)
                -> ds['time'] contains Python datetime objects.

    Returns
    -------
    xr.Dataset
        Dataset with the converted time coordinate added/updated.

    Examples
    --------
    # Typical buoy usage (TIME -> TIME)
    ds = converttoDatetimeList(ds)

    # Satellite file where original coordinate is 'time'
    ds = converttoDatetimeList(ds, timeVar='time')  # writes to 'TIME'

    # If you want to keep the same name ('time'):
    ds = converttoDatetimeList(ds, timeVar='time', outVar=None)
    """
    if timeVar not in ds:
        raise KeyError(
            f"timeVar '{timeVar}' not found in dataset variables. "
            f"Available variables: {list(ds.data_vars.keys()) + list(ds.coords.keys())}"
        )

    time_arr = ds[timeVar].values
    # Use pandas for robust parsing, then convert to Python datetime objects
    tval = pd.to_datetime(time_arr)
    time_series = np.array(
        [datetime(dtm.year, dtm.month, dtm.day, dtm.hour, dtm.minute, dtm.second)
         for dtm in tval]
    )

    target_name = timeVar if outVar is None else outVar
    ds[target_name] = time_series

    return ds


def get_fileName_prefix(lon: float, lat: float) -> str:
    """
    Build a standardized filename prefix from latitude / longitude.

    This is tailored to TAO-style locations where lat/lon are on
    integer degrees.

    Examples
    --------
    lat = -9,  lon = -95   ->  'T_09S_095W'
    lat =  0,  lon = -170  ->  'T_00N_170W'
    lat =  2,  lon = 165   ->  'T_02N_165E'

    Parameters
    ----------
    lon : float
        Longitude in degrees (-180 to 180). West is negative.
    lat : float
        Latitude in degrees (-90 to 90). South is negative.

    Returns
    -------
    prefix : str
        String of the form 'T_{lat:02d}{N/S}_{lon:03d}{E/W}'.

    Notes
    -----
    - Degrees are cast to `int(abs(...))`, so use with integer-like
      TAO positions.
    - This helper is used for naming collocated products (ERA5, QS, etc.).
    """
    lat_units = "S" if lat < 0 else "N"
    lon_units = "W" if lon < 0 else "E"

    lat_deg = int(abs(lat))
    lon_deg = int(abs(lon))

    prefix = f"T_{lat_deg:02d}{lat_units}_{lon_deg:03d}{lon_units}"
    return prefix


def _lat_lon_from_token(token: str) -> Tuple[float, float]:
    """
    Internal helper: parse a token like 'T0N95W' into (lat, lon).

    Parameters
    ----------
    token : str
        String of the form 'T{lat}{N/S}{lon}{E/W}', e.g. 'T8S110W'.

    Returns
    -------
    lat, lon : (float, float)
        Signed latitude and longitude in degrees.

    Raises
    ------
    ValueError
        If token does not match the expected pattern or is out of range.
    """
    match = re.fullmatch(r"T(\d{1,2})([NS])(\d{1,3})([EW])", token)
    if not match:
        raise ValueError(f"Invalid TAO token: {token}")

    lat_deg = int(match.group(1))
    lat_hem = match.group(2)
    lon_deg = int(match.group(3))
    lon_hem = match.group(4)

    lat = lat_deg if lat_hem == "N" else -lat_deg
    lon = lon_deg if lon_hem == "E" else -lon_deg

    if not (-90 <= lat <= 90):
        raise ValueError(f"Latitude out of range from token '{token}': {lat}")
    if not (-180 <= lon <= 180):
        raise ValueError(f"Longitude out of range from token '{token}': {lon}")

    return lat, lon


def parse_prefix(filename: str) -> str:
    """
    Extract the TAO buoy lat/lon from a filename and return the
    standardized prefix used in collocated products.

    Typical TAO filenames contain a token of the form:

        T{lat}{N/S}{lon}{E/W}

    e.g.
        'TAO_T0N95W_PM920A-20100802_D_SST_10min.nc'
        'TAO_T8S110W_PM691A-20070731_D_SST_10min.nc'

    Parameters
    ----------
    filename : str
        Full path or basename of a TAO buoy NetCDF file.

    Returns
    -------
    prefix : str
        Prefix 'T_{lat:02d}{N/S}_{lon:03d}{E/W}', e.g. 'T_00N_095W',
        constructed from the lat/lon in the filename.

    Raises
    ------
    ValueError
        If the filename does not contain a recognizable TAO token
        or if the lat/lon inferred from that token are out of range.

    Examples
    --------
    >>> parse_prefix("TAO_T0N95W_PM920A-20100802_D_SST_10min.nc")
    'T_00N_095W'
    """
    name = Path(filename).name

    # Look for T{lat}{N/S}{lon}{E/W}, e.g. T0N95W, T8S110W, T5N165E
    match = re.search(r"T(\d{1,2}[NS]\d{1,3}[EW])", name)
    if not match:
        raise ValueError(
            f"Could not extract TAO lat/lon token from filename: {filename}"
        )

    token = match.group(0)  # full token, e.g. 'T0N95W'
    lat, lon = _lat_lon_from_token(token)

    # Re-use the standardized prefix builder
    return get_fileName_prefix(lon, lat)


__all__ = [
    "remove_duplicate_in_time",
    "converttoDatetimeList",
    "get_fileName_prefix",
    "parse_prefix",
]
