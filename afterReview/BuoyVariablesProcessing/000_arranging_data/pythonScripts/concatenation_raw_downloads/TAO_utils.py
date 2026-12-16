# TAO_utils.py
import pandas as pd
import numpy as np
import re
from pathlib import Path
import sys
from datetime import datetime, timedelta


def get_fileName_prefix(lon: float, lat: float) -> str:
    """
    Build a filename prefix based on latitude / longitude.

    Examples
    --------
    lat = -9, lon = -95  ->  'T_09S_095W'
    lat =  0, lon = -170 ->  'T_00N_170W'
    lat =  2, lon = 165  ->  'T_02N_165E'

    Parameters
    ----------
    lon : float
        Longitude in degrees (-180 to 180).
    lat : float
        Latitude in degrees (-90 to 90).

    Returns
    -------
    prefix : str
        String of the form 'T_{lat}{N/S}_{lon}{E/W}' with zero-padded
        degrees, suitable for naming collocated ERA5 files.
    """
    lat_units = "S" if lat < 0 else "N"
    lon_units = "W" if lon < 0 else "E"

    # Assume degrees are effectively integers (e.g., TAO locations)
    lat_deg = int(abs(lat))
    lon_deg = int(abs(lon))

    prefix = f"T_{lat_deg:02d}{lat_units}_{lon_deg:03d}{lon_units}"
    return prefix


def parse_prefix(filename: str) -> str:
    """
    Extract the TAO buoy lat/lon from its filename and return the
    corresponding prefix used for collocated ERA5 files.

    Example filenames
    -----------------
    TAO_T0N95W_PM920A-20100802_D_SST_10min.nc
    TAO_T0N170W_PM691A-20070731_D_SST_10min.nc

    These contain a token of the form:
        T{lat}{N/S}{lon}{E/W}
    e.g. 'T0N95W', 'T8S110W', 'T5N165E'.

    Parameters
    ----------
    filename : str
        Full path or basename of a TAO buoy NetCDF file.

    Returns
    -------
    prefix : str
        prefix 'T_{lat}{N/S}_{lon}{E/W}', e.g. 'T_00N_095W'.

    Raises
    ------
    ValueError
        If the filename does not contain a recognizable lat/lon token,
        or the inferred lat/lon are out of range.
    """
    name = Path(filename).name

    # Regex for T{lat}{N/S}{lon}{E/W}
    # lat: 1–2 digits, lon: 1–3 digits
    match = re.search(r"T(\d{1,2})([NS])(\d{1,3})([EW])", name)

    if not match:
        raise ValueError(f"Could not extract lat/lon from filename: {filename}")

    lat_deg = int(match.group(1))
    lat_hem = match.group(2)
    lon_deg = int(match.group(3))
    lon_hem = match.group(4)

    # Apply sign
    lat = lat_deg if lat_hem == "N" else -lat_deg
    lon = lon_deg if lon_hem == "E" else -lon_deg

    # Sanity checks
    if not (-90 <= lat <= 90):
        raise ValueError(f"Latitude out of range in filename {filename}: {lat}")

    if not (-180 <= lon <= 180):
        raise ValueError(f"Longitude out of range in filename {filename}: {lon}")

    # Return prefix based on signed lat/lon
    return get_fileName_prefix(lon, lat)
