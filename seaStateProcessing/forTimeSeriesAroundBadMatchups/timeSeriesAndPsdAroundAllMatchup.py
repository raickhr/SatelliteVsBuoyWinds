import sys
import os
import warnings
from datetime import datetime
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
import xarray as xr
from mpi4py import MPI

# ============== CONFIGURATION =====================
LAT_LIST = [-9, -8, -5, -2, 0, 2, 5, 8, 9]
LON_LIST = [-95, -110, -125, -140, -155, -170, -180, 165]
TASKS: List[Tuple[int, int]] = [(lat, lon) for lat in LAT_LIST for lon in LON_LIST]

ROOT_DIR = Path('/srv/data2/srai_poseidon/srai_poseidon/observation/SatelliteVsBuoy/downloads')
BUOY_DIR = ROOT_DIR / 'Buoy' / 'TAO_data' / 'WINDS'
METOP_DIR = ''  # empty subdir ok
SAT_DIR = Path('/srv/data2/srai_poseidon/srai_poseidon/observation/SatelliteVsBuoy/codes/seaStateProcessing/siteWiseLinearRegression/QuikSCAT_siteWisedata')

# ============== MPI SETUP ========================
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# ============== LOGGING ==========================
def log(msg, level='INFO', location=''):
    colors = {'INFO': '\033[94m',
              'OK': '\033[92m',
              'WARN': '\033[93m',
              'ERR': '\033[91m'}
    prefix = f"[Rank {rank}] [{location}] {colors.get(level, '')}[{level}]"
    endc = '\033[0m'
    print(f"{prefix} {msg}{endc}")
    sys.stdout.flush()

# ============== HELPERS ==========================

def distribute_tasks(tasks: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Distribute tasks evenly across MPI ranks."""
    avg, rem = divmod(len(tasks), size)
    counts = [avg + 1 if r < rem else avg for r in range(size)]
    starts = [sum(counts[:r]) for r in range(size)]
    ends = [start + count for start, count in zip(starts, counts)]
    return tasks[starts[rank]:ends[rank]]

def convert_to_datetime(ds: xr.Dataset, time_var: str = 'TIME') -> xr.Dataset:
    """Convert time variable in dataset to Python datetime objects."""
    try:
        times = pd.to_datetime(ds[time_var].to_numpy())
        ds = ds.assign_coords({time_var: np.array([datetime(*dt.timetuple()[:6]) for dt in times])})
        return ds
    except Exception as e:
        log(f"Failed to convert {time_var} to datetime: {e}", level='ERR')
        raise

def format_coord(lat: int, lon: int) -> str:
    """Format latitude and longitude into '009S_095W' style."""
    lat_unit = 'S' if lat < 0 else 'N'
    lon_unit = 'W' if lon < 0 else 'E'
    return f"{abs(lat):03d}{lat_unit}_{abs(lon):03d}{lon_unit}"

# ---------------- FFT utilities ------------------

def _mirror_right_no_endpoints(x: np.ndarray) -> np.ndarray:
    """Even extension to the right: [x0, ..., x_{N-1}, x_{N-2}, ..., x1]."""
    x = np.asarray(x)
    if x.ndim != 1 or x.size < 3:
        raise ValueError("x must be 1-D with at least 3 points for mirroring.")
    return np.concatenate([x, x[-2:0:-1]])

def spectrum_and_psd_per_hour(x: np.ndarray, dt_sec: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    One-sided PSD per hour (cph) after right-side mirroring, with rectangular window.
    Returns:
      cph : cycles per hour frequency grid
      psd_cph : PSD in (units(x)^2) / (cycles/hour)
    """
    x = np.asarray(x, float)
    x = x - x.mean()
    x = _mirror_right_no_endpoints(x)
    N = x.size

    X = np.fft.rfft(x)
    freqs_Hz = np.fft.rfftfreq(N, d=dt_sec)

    # Two-sided periodogram per Hz: (dt/N) * |X|^2
    S_Hz = (dt_sec / N) * (np.abs(X) ** 2)

    # Make it one-sided (double interior bins)
    if N % 2 == 0:
        if S_Hz.size > 2:
            S_Hz[1:-1] *= 2.0
    else:
        if S_Hz.size > 1:
            S_Hz[1:] *= 2.0

    # Convert to cph axis/units
    cph = freqs_Hz * 3600.0
    psd_cph = S_Hz / 3600.0
    return cph, psd_cph

def ensure_output_vars(ds: xr.Dataset) -> xr.Dataset:
    """
    Ensure PSD variables exist with dims ('QS_TIME','cycles_per_hour').
    Requires that ds already has coords QS_TIME and cycles_per_hour.
    """
    if 'QS_TIME' not in ds.dims:
        raise ValueError("Dataset is missing 'QS_TIME' dimension.")
    if 'cycles_per_hour' not in ds.dims:
        raise ValueError("Dataset is missing 'cycles_per_hour' dimension.")

    nT = ds.dims['QS_TIME']
    nF = ds.dims['cycles_per_hour']
    zeros_f = np.full((nT, nF), np.nan, dtype=np.float32)

    def ensure_var(name: str, attrs: dict):
        if name not in ds:
            ds[name] = xr.DataArray(
                zeros_f.copy(),
                dims=('QS_TIME', 'cycles_per_hour'),
                coords={'QS_TIME': ds['QS_TIME'], 'cycles_per_hour': ds['cycles_per_hour']},
                attrs=attrs
            )

    ensure_var('RELH_PSD', {'long_name':'Power Spectral Density (Relative Humidity)', 'units':'(%^2)/cph'})
    ensure_var('AIRT_PSD', {'long_name':'Power Spectral Density (Air Temperature)', 'units':'(degC^2)/cph'})
    ensure_var('SST_PSD',  {'long_name':'Power Spectral Density (Sea Surface Temperature)', 'units':'(degC^2)/cph'})
    ensure_var('UWND_PSD', {'long_name':'Power Spectral Density (Zonal Wind)', 'units':'(m^2 s^-2)/cph'})
    ensure_var('VWND_PSD', {'long_name':'Power Spectral Density (Meridional Wind)', 'units':'(m^2 s^-2)/cph'})

    return ds

# ---------------- Matching + extraction ------------------

def match_times(
    ds_sat: xr.Dataset,
    ds_buoy: xr.Dataset,
    coord_str: str,
    sat_time_var: str = 'time',
    buoy_time_var: str = 'TIME',
    tolerance_sec: int = 600,
) -> Tuple[Optional[xr.Dataset], Optional[xr.Dataset]]:
    """Match timestamps within tolerance and build buoy time series windows and PSDs."""
    ds_buoy = ds_buoy.rename({buoy_time_var: 'TAO_TIME'}).drop_vars(['LATITUDE', 'LONGITUDE'], errors='ignore')

    time_sat = ds_sat['QS_TIME'].to_numpy()
    time_buoy = ds_buoy['TAO_TIME'].to_numpy()

    if len(time_sat) == 0 or len(time_buoy) == 0:
        log("Empty satellite or buoy time array", level='ERR', location=coord_str)
        return None, None

    # two-pointer match
    indices: List[Tuple[int, int]] = []
    i = j = 0
    while i < len(time_sat) and j < len(time_buoy):
        diff = abs((np.datetime64(time_sat[i]) - np.datetime64(time_buoy[j])) / np.timedelta64(1, 's'))
        if diff < tolerance_sec:
            indices.append((i, j))
            i += 1
            j += 1
        elif time_sat[i] < time_buoy[j]:
            i += 1
        else:
            j += 1

    if not indices:
        log("No time matches found", level='WARN', location=coord_str)
        return None, None

    log(f"{len(indices)} matches found", level='INFO', location=coord_str)
    indices = np.array(indices, dtype=int)
    idx_sat, idx_buoy = indices[:, 0], indices[:, 1]

    # window half-width in 10-min samples (your previous used 72)
    twindow = 576  # 576 * 10 min = 4 days each side
    step_sec = 600  # 10 minutes
    tseries_list: List[xr.Dataset] = []
    psd_rows: dict = {name: [] for name in ['RELH_PSD', 'AIRT_PSD', 'SST_PSD', 'UWND_PSD', 'VWND_PSD']}
    kept_sat_times: List[np.datetime64] = []

    for k in range(len(idx_buoy)):
        j0 = idx_buoy[k]
        t0 = time_buoy[j0]

        # bounds in index space
        i_start = j0 - twindow
        i_end   = j0 + twindow - 1

        if i_start < 0 or i_end >= len(time_buoy):
            continue

        # ensure window spans expected duration (±twindow steps around center within tolerance)
        start_ok = (t0 - time_buoy[i_start]).astype('timedelta64[s]').astype(int) < (twindow +1) * step_sec
        end_ok   = (time_buoy[i_end] - t0).astype('timedelta64[s]').astype(int) < (twindow +1)* step_sec
        if not (start_ok and end_ok):
            continue

        sub = ds_buoy.isel(TAO_TIME=slice(i_start, i_end + 1))


        # center time as coordinate TIME_DELTA_SEC (rounded to 10-min grid)
        rel_s = (np.array(sub['TAO_TIME'].to_numpy() - t0, dtype ='timedelta64[s]'))
        rel_s = (rel_s / np.timedelta64(1, 's')).astype('int64')
        rel_s = np.round(rel_s / step_sec) * step_sec
        sub = sub.assign_coords({'TAO_TIME': np.array(rel_s, dtype = 'timedelta64[s]').astype(int)})
        sub = sub.rename({'TAO_TIME': 'TIME_DELTA_SEC'})
        sub = sub.expand_dims({'QS_TIME': [ds_sat['QS_TIME'].values[idx_sat[k]]]}, axis=0)


        # thisTimeSeriesDS = ds_buoy.isel(TAO_TIME=slice(startIndex, endIndex+1))
        # timeDelta = np.array(thisTimeSeriesDS['TAO_TIME'] - thisDate, dtype='timedelta64[s]')
        # timeDelta = (timeDelta / np.timedelta64(1, 's')).astype('int64')
        # timeDelta = np.round(timeDelta/600)*600  # round to nearest 10 minutes
        # timeDelta = np.array(timeDelta, dtype='timedelta64[s]')
        # thisTimeSeriesDS = thisTimeSeriesDS.assign_coords({'TAO_TIME': timeDelta.astype('timedelta64[s]').astype(int)})
        # thisTimeSeriesDS = thisTimeSeriesDS.rename({'TAO_TIME': 'TIME_DELTA_SEC'})
        # thisTimeSeriesDS = thisTimeSeriesDS.expand_dims({'QS_TIME': [ds_sat['QS_TIME'].values[idx_sat[k]]]}, axis=0)

        tseries_list.append(sub)
        kept_sat_times.append(ds_sat['QS_TIME'].values[idx_sat[k]])

        # ---- compute PSD rows for requested variables ----
        for var_name, psd_name in [('RELH_TS','RELH_PSD'),
                                   ('AIRT_TS','AIRT_PSD'),
                                   ('SST_TS','SST_PSD'),
                                   ('UWND_TS','UWND_PSD'),
                                   ('VWND_TS','VWND_PSD')]:
            x = np.asarray(sub[var_name].squeeze().values, float)
            cph, psd = spectrum_and_psd_per_hour(x, dt_sec=step_sec)
            psd_rows[psd_name].append((cph, psd))

    if not tseries_list:
        log("No valid time windows after screening.", level='WARN', location=coord_str)
        return None, None

    # concat all buoy windows along QS_TIME
    allBuoyDS = xr.concat(tseries_list, dim='QS_TIME')
    allBuoyDS = allBuoyDS.assign_coords(QS_TIME=np.array(kept_sat_times))

    # ---- finalize PSD arrays into allBuoyDS ----
    # assume all cph grids identical (they should be with fixed window); take from first
    cph = psd_rows['RELH_PSD'][0][0]
    allBuoyDS = allBuoyDS.assign_coords(cycles_per_hour=('cycles_per_hour', cph))
    allBuoyDS = allBuoyDS.expand_dims({'cycles_per_hour': cph}, axis=1) if 'cycles_per_hour' not in allBuoyDS.dims else allBuoyDS

    # create empty PSD variables, then fill row-wise
    allBuoyDS = allBuoyDS.assign(
        RELH_PSD=(('QS_TIME','cycles_per_hour'), np.full((allBuoyDS.dims['QS_TIME'], cph.size), np.nan, dtype=np.float32)),
        AIRT_PSD=(('QS_TIME','cycles_per_hour'), np.full((allBuoyDS.dims['QS_TIME'], cph.size), np.nan, dtype=np.float32)),
        SST_PSD =(('QS_TIME','cycles_per_hour'), np.full((allBuoyDS.dims['QS_TIME'], cph.size), np.nan, dtype=np.float32)),
        UWND_PSD=(('QS_TIME','cycles_per_hour'), np.full((allBuoyDS.dims['QS_TIME'], cph.size), np.nan, dtype=np.float32)),
        VWND_PSD=(('QS_TIME','cycles_per_hour'), np.full((allBuoyDS.dims['QS_TIME'], cph.size), np.nan, dtype=np.float32)),
    )

    # fill
    for row_idx in range(allBuoyDS.dims['QS_TIME']):
        for psd_name in psd_rows.keys():
            _, psd = psd_rows[psd_name][row_idx]
            allBuoyDS[psd_name][row_idx, :] = xr.DataArray(psd, dims=['cycles_per_hour'], coords={'cycles_per_hour': cph})

    # select sat subset matching kept indices (in the same order we built)
    ds_sat_sel = ds_sat.sel(QS_TIME=np.array(kept_sat_times))

    return ds_sat_sel, allBuoyDS

# ============== MAIN PROCESSING ==================
def process_matchup(lat: int, lon: int) -> None:
    coord_str = format_coord(lat, lon)

    buoy_file = BUOY_DIR / f'T_{coord_str}_xrr_COARE3p5_2013_2020_2hrMeanVar.nc'
    sat_file = SAT_DIR / f'T_{coord_str}_QuikSCAT_matchups_All.nc'
    output_filename = f'T_{coord_str}QS_Matchup_allMatchupsTimeSeriesWithFFT.nc'
    out_file = BUOY_DIR / METOP_DIR / 'forAllMatchUpsTseries' / output_filename

    if out_file.exists():
        try:
            with xr.open_dataset(out_file, engine='h5netcdf') as ds:
                ds.load()
            log(f"{output_filename} already exists and is valid, skipping.", level='INFO', location=coord_str)
            return
        except Exception as e:
            log(f"{output_filename} is corrupt or unreadable. Deleting and regenerating. Error: {e}", level='WARN', location=coord_str)
            out_file.unlink()

    if not buoy_file.exists():
        log(f"Missing buoy file: {buoy_file}", level='WARN', location=coord_str)
        return
    if not sat_file.exists():
        log(f"Missing satellite file: {sat_file}", level='WARN', location=coord_str)
        return

    log("Processing", level='INFO', location=coord_str)

    try:
        ds_buoy = xr.open_dataset(buoy_file)
        ds_sat = xr.open_dataset(sat_file)

        # ensure QS_TIME is the dimension on sat
        if 'count' in ds_sat.dims:
            ds_sat = ds_sat.swap_dims({'count': 'QS_TIME'})

        ds_buoy = convert_to_datetime(ds_buoy, 'TIME')
        ds_sat = convert_to_datetime(ds_sat, 'QS_TIME')

        ds_buoy = ds_buoy.sortby('TIME')
        ds_sat = ds_sat.sortby('QS_TIME')

        # select levels per variable (and drop the indexed dim from each var)
        ds_buoy = ds_buoy.assign(
            WDIR = ds_buoy.WDIR.sel(HEIGHT=4.0, drop=True),
            WSPD = ds_buoy.WSPD.sel(HEIGHT=4.0, drop=True),
            UWND = ds_buoy.UWND.sel(HEIGHT=4.0, drop=True),
            VWND = ds_buoy.VWND.sel(HEIGHT=4.0, drop=True),
            AIRT = ds_buoy.AIRT.sel(HEIGHT=3.0, drop=True),
            RELH = ds_buoy.RELH.sel(HEIGHT=3.0, drop=True),
            SST  = ds_buoy.SST.sel(DEPTH=1.0, drop=True),
        )

        # keep only the variables you want
        ds_buoy = ds_buoy[['WDIR', 'WSPD', 'UWND', 'VWND', 'SST', 'AIRT', 'RELH']]

        # remove leftover coordinate variables (if any) so HEIGHT/DEPTH don’t hang around
        #ds_buoy = ds_buoy.reset_coords(names=['HEIGHT', 'DEPTH'], drop=True)

        ds_buoy = ds_buoy.rename_vars({
            'WDIR': 'WDIR_TS',
            'WSPD': 'WSPD_TS',
            'UWND': 'UWND_TS',
            'VWND': 'VWND_TS',
            'SST':  'SST_TS',
            'AIRT': 'AIRT_TS',
            'RELH': 'RELH_TS'
        })

        ds_sat_sel, ds_buoy_sel = match_times(ds_sat, ds_buoy, coord_str=coord_str)
        if ds_sat_sel is None:
            return

        merged = xr.merge([ds_sat_sel, ds_buoy_sel])
        out_file.parent.mkdir(parents=True, exist_ok=True)
        merged.to_netcdf(out_file, unlimited_dims='QS_TIME')
        log(f"Saved to {out_file}", level='OK', location=coord_str)

    except Exception as e:
        log(f"Exception during processing: {e}", level='ERR', location=coord_str)

# ============== MAIN =============================
def main():
    my_tasks = distribute_tasks(TASKS)
    for lat, lon in my_tasks:
        process_matchup(lat, lon)

if __name__ == "__main__":
    main()

