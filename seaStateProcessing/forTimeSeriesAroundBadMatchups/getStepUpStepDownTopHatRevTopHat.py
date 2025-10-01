#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Detect local step-up / step-down, narrow top-hat, and narrow reverse top-hat
events in TAO time series adjacent to satellite matchup times and write summary
metrics back into each NetCDF file.

Notes on units:
- The detector expects x as a coordinate array (here: TIME_DELTA_SEC).
- We report event centers/widths in MINUTES (x / 60) for convenience.
  (TODO: your variable name *_CENTER_HR implies hours; attrs currently say minutes.
   Either rename the variable to *_CENTER_MIN or change the attribute to “hours”.)
"""

import sys
import os
import warnings
from datetime import datetime
from pathlib import Path
from glob import glob

import numpy as np
import pandas as pd
import xarray as xr
from scipy.signal import savgol_filter, find_peaks
from mpi4py import MPI

# ============== CONFIGURATION =====================
# Files to process (one file per buoy site/time series)
fileList = glob('/srv/data2/srai_poseidon/srai_poseidon/observation/SatelliteVsBuoy/downloads/Buoy/TAO_data/WINDS/forAllMatchUpsTseries/*.nc')

ROOT_DIR = Path('/srv/data2/srai_poseidon/srai_poseidon/observation/SatelliteVsBuoy/downloads')
BUOY_DIR = ROOT_DIR / 'Buoy/TAO_data/WINDS'
METOP_DIR = ''
SAT_DIR = Path('/srv/data2/srai_poseidon/srai_poseidon/observation/SatelliteVsBuoy/codes/seaStateProcessing/siteWiseLinearRegression/QuikSCAT_siteWisedata')

# ============== MPI SETUP ========================
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# ============== LOGGING ==========================
def log(msg, level='INFO', location=''):
    colors = {'INFO': '\033[94m',
              'OK':   '\033[92m',
              'WARN': '\033[93m',
              'ERR':  '\033[91m'}
    prefix = f"[Rank {rank}] [{location}] {colors.get(level, '')}[{level}]"
    endc = '\033[0m'
    print(f"{prefix} {msg}{endc}")
    sys.stdout.flush()

# ============== HELPERS =====================================================

def distribute_tasks(tasks):
    """
    Distribute tasks evenly across MPI ranks (contiguous blocks).
    Returns the slice of 'tasks' that this rank should process.
    """
    n = len(tasks)
    if n == 0:
        return []
    avg, rem = divmod(n, size)
    counts = [avg + 1 if r < rem else avg for r in range(size)]
    starts = [sum(counts[:r]) for r in range(size)]
    ends   = [s + c for s, c in zip(starts, counts)]
    return tasks[starts[rank]:ends[rank]]

def _mad(x):
    """
    Robust noise scale estimator (approx σ for Gaussian noise):
        MAD = median(|x - median(x)|)
        sigma ≈ 1.4826 * MAD
    """
    x = np.asarray(x)
    med = np.median(x)
    return 1.4826 * np.median(np.abs(x - med))

def _quad_refine(x, y, i):
    """
    Sub-sample peak/edge refinement: fit y = a x^2 + b x + c
    to (i-1, i, i+1) and return the vertex x* = -b/(2a).
    Falls back to x[i] if a ≈ 0.
    """
    n = len(y)
    i0, i1, i2 = max(0, i-1), i, min(n-1, i+1)
    X = np.array([x[i0], x[i1], x[i2]], float)
    Y = np.array([y[i0], y[i1], y[i2]], float)
    A = np.vstack([X**2, X, np.ones_like(X)]).T
    a, b, _ = np.linalg.lstsq(A, Y, rcond=None)[0]
    return x[i1] if a == 0 else float(-b / (2 * a))

# ============== DETECTOR (single best event per series) =====================

def detect_steps_and_narrow_tophat(
    x, y,
    detrend=True,
    smooth_win=3, smooth_poly=2,
    deriv_win=3, deriv_poly=2,
    prom_k=2.0,                 # derivative-peak prominence = prom_k * MAD(dy)
    min_seg_frac=0.2,           # step model: each side ≥ this fraction of samples
    narrow_min_pts=3,           # min width (in samples) for "narrow" hat/dip
    narrow_max_pts=18,          # max width (in samples) for "narrow" hat/dip
    bic_delta=6.0               # minimum BIC gain over "none" to accept a model
):
    """
    Model selection among: none, step-up, step-down, narrow top-hat, narrow reverse top-hat.
    Returns one dict with keys:
        type: {'none','step-up','step-down','narrow top-hat','narrow reverse top-hat'}
        bic_gain: float
        center:   float (minutes)  -- for step: midpoint; for hat: plateau center
        amplitude: float           -- step jump (right-left) or hat amplitude (plateau - sides avg)
        score:    float            -- SNR-like (|amplitude| / noise scale)
    All times are returned in MINUTES from TIME_DELTA_SEC via division by 60.
    """
    x = np.asarray(x)
    y = np.asarray(y, float)
    n = len(y)
    if n < 5:
        # Minimal stub when series is too short
        return {'type':'none', 'bic_gain':0.0, 'center':0.0, 'amplitude':0.0, 'score':0.0}

    # ---- 0) Detrend and smooth to stabilize derivative while preserving edges
    y0 = y.copy()
    if detrend:
        # remove linear trend a*x + b (helps when baseline drifts)
        A = np.vstack([x, np.ones_like(x)]).T
        a, b = np.linalg.lstsq(A, y0, rcond=None)[0]
        y0 = y0 - (a * x + b)

    sw = max(3, smooth_win | 1)  # ensure odd, at least 3
    y_s = savgol_filter(y0, sw, smooth_poly) if sw < n else y0

    # ---- 1) First derivative and noise-adaptive peak picking
    dw = max(3, deriv_win | 1)   # ensure odd, at least 3
    dx = float(np.mean(np.diff(x)))
    dy = savgol_filter(y_s, dw, deriv_poly, deriv=1, delta=dx)

    sig_d = _mad(dy)
    prom  = float(prom_k * sig_d) if sig_d > 0 else None
    pos_idx, _ = find_peaks( dy, prominence=prom, distance=2)  # rising edges
    neg_idx, _ = find_peaks(-dy, prominence=prom, distance=2)  # falling edges

    # ---- 2) Null model (no step, one mean): its BIC is the baseline to beat
    mu0  = float(np.mean(y_s))
    RSS0 = float(np.sum((y_s - mu0)**2))
    BIC0 = n * np.log((RSS0 + 1e-12) / n) + 1 * np.log(n)

    # Storage for the winning model
    best = {'type':'none', 'bic_gain':0.0, 'center':0.0, 'amplitude':0.0, 'score':0.0}

    def consider(model_type, RSS, p, payload):
        """
        Compare candidate model BIC against BIC0 and, if it beats by ≥ bic_delta
        and improves upon the current best, promote it to 'best'.
        """
        BIC  = n * np.log((RSS + 1e-12) / n) + p * np.log(n)
        gain = BIC0 - BIC
        nonlocal best
        if (gain > best.get('bic_gain', 0.0)) and (gain >= bic_delta):
            best = {'type': model_type, 'bic_gain': float(gain), **payload}

    # ---- 3) One-step model (step-up/down): scan all splits with minimum segment sizes
    min_seg = max(1, int(min_seg_frac * n))
    k_range = np.arange(min_seg, n - min_seg + 1)
    if k_range.size > 0:
        # means for all splits via cumulative sums (vectorized, O(n))
        csum      = np.cumsum(y_s)
        left_sum  = csum[k_range - 1]
        right_sum = csum[-1] - csum[k_range - 1]
        muL = left_sum / k_range
        muR = right_sum / (n - k_range)

        # RSS for each split using identity: sum(y - mu)^2 = sum(y^2) - n*mu^2
        y2sum    = np.cumsum(y_s**2)
        left_y2  = y2sum[k_range - 1]
        right_y2 = y2sum[-1] - y2sum[k_range - 1]
        RSS1s = (left_y2 - k_range * (muL**2)) + (right_y2 - (n - k_range) * (muR**2))

        # pick the split with minimum RSS
        k_best = int(k_range[np.argmin(RSS1s)])
        muL_b  = float(np.mean(y_s[:k_best])) if k_best > 0 else mu0
        muR_b  = float(np.mean(y_s[k_best:])) if k_best < n else mu0
        RSS1   = float(np.min(RSS1s))
        jump   = muR_b - muL_b
        kind   = 'step-up' if jump > 0 else 'step-down'

        # step position between samples k_best-1 and k_best
        if 1 <= k_best < n:
            x_mid = 0.5 * (x[k_best-1] + x[k_best])
        else:
            x_mid = x[k_best-1] if k_best > 0 else x[0]

        # noise scale from residuals of the null model
        sigma = np.std(y_s - mu0) + 1e-12
        score = float(abs(jump) / sigma)

        consider(kind, RSS1, p=2, payload={
            'center': float(x_mid) / 60.0,  # minutes from seconds
            'amplitude': float(jump),
            'score': score
        })

    # ---- 4) Two-change "narrow" models: pair opposite-signed derivative peaks
    # (a) pos->neg ⇒ narrow top-hat (bump); (b) neg->pos ⇒ narrow reverse top-hat (dip)
    def eval_pair(L, R, polarity):
        """Evaluate a candidate hat with edges at derivative peaks L (left) and R (right)."""
        if not (0 <= L < R < n):
            return
        width_pts = R - L
        if width_pts < narrow_min_pts or width_pts > narrow_max_pts:
            return

        # Fit a 3-mean piecewise-constant model over the full record for BIC comparability
        mu1 = float(np.mean(y_s[:L])) if L > 0 else float(np.mean(y_s[:1]))
        mu2 = float(np.mean(y_s[L:R]))
        mu3 = float(np.mean(y_s[R:])) if R < n else float(np.mean(y_s[-1:]))

        # RSS via cumulative sums (same identity as above)
        y2sum = np.cumsum(y_s**2)
        S     = np.cumsum(y_s)

        def seg_RSS(a, b, mu):
            if b <= a:
                return 0.0
            nseg  = b - a
            sum_y = S[b-1] - (S[a-1] if a > 0 else 0.0)
            sum_y2= y2sum[b-1] - (y2sum[a-1] if a > 0 else 0.0)
            return float(sum_y2 - nseg * (mu**2))

        RSS = seg_RSS(0, L, mu1) + seg_RSS(L, R, mu2) + seg_RSS(R, n, mu3)

        # classify by plateau contrast
        bg   = 0.5 * (mu1 + mu3)
        amp  = mu2 - bg
        mtyp = 'narrow top-hat' if amp > 0 else 'narrow reverse top-hat'

        # optional polarity consistency check
        if polarity == +1 and amp < 0:
            return
        if polarity == -1 and amp > 0:
            return

        # refine edges to sub-sample in x
        xL = _quad_refine(x, dy, L)
        xR = _quad_refine(x, dy, R)
        center = 0.5 * (xL + xR)
        width  = (xR - xL)

        # local noise scale (robust)
        sigma_loc = _mad(y_s) or (np.std(y_s) + 1e-12)
        score     = float(abs(amp) / sigma_loc)

        consider(mtyp, RSS, p=3, payload={
            'center': float(center) / 60.0,     # minutes from seconds
            'amplitude': float(amp),
            'score': score
        })

    # Build candidate pairs from derivative peaks
    for L in pos_idx:
        rights = neg_idx[neg_idx > L]  # pos -> neg (bump)
        for R in rights:
            eval_pair(int(L), int(R), polarity=+1)

    for L in neg_idx:
        rights = pos_idx[pos_idx > L]  # neg -> pos (dip)
        for R in rights:
            eval_pair(int(L), int(R), polarity=-1)

    return best

# ============== PER-FILE PROCESSING =========================================

def get_step_info(da):
    """
    Run detector on a 1D DataArray 'da' with coordinate TIME_DELTA_SEC and return a small dict.
    We assume 'da' has a uniform 'TIME_DELTA_SEC' axis centered around QS over a window.
    """
    result = detect_steps_and_narrow_tophat(
        x = da.TIME_DELTA_SEC.to_numpy(),
        y = da.to_numpy(),
        detrend=True,
        smooth_win=13,  smooth_poly=2,
        deriv_win=3,   deriv_poly=2,
        prom_k=3.0,               # stricter edge prominence (noisier signals)
        min_seg_frac=0.25,
        narrow_min_pts=6,
        narrow_max_pts=12,
        bic_delta=6.0
    )

    # Map types to int labels (unchanged)
    typeToInt = {
        'none': 0,
        'step-up': 1,
        'step-down': 2,
        'narrow top-hat': 3,
        'narrow reverse top-hat': 4
    }

    return {
        'type':      typeToInt.get(result['type'], 0),
        'bic_gain':  result.get('bic_gain', 0.0),
        'center':    result.get('center', 0.0),     # minutes
        'amplitude': result.get('amplitude', 0.0),
        'score':     result.get('score', 0.0)
    }

def _ensure_output_vars(ds):
    """
    Ensure output variables exist in the dataset with correct dims/dtype/attrs.
    Creates variables along the 'QS_TIME' dimension if missing.
    NOTE: Attribute text says 'minutes' but names include *_CENTER_HR. Leaving
    names unchanged to preserve downstream compatibility.
    """
    if 'QS_TIME' not in ds.dims:
        raise ValueError("Dataset is missing 'QS_TIME' dimension.")

    nT = ds.dims['QS_TIME']
    zeros_f = np.zeros(nT, dtype=np.float32)
    zeros_i = np.zeros(nT, dtype=np.int16)

    def ensure_var(name, data, attrs):
        if name in ds:
            return
        ds[name] = xr.DataArray(data.copy(), dims=['QS_TIME'])
        ds[name].attrs.update(attrs)

    # RELH
    ensure_var('RELH_STEP_TYPE',       zeros_i, {'long_name':'Step/Top-hat type for RELH time series'})
    ensure_var('RELH_STEP_BIC_GAIN',   zeros_f, {'long_name':'BIC gain over null model for RELH time series'})
    ensure_var('RELH_STEP_CENTER_HR',  zeros_f, {'long_name':'Center time (minutes) of detected step/top-hat for RELH time series'})
    ensure_var('RELH_STEP_AMPLITUDE',  zeros_f, {'long_name':'Amplitude of detected step/top-hat for RELH time series'})
    ensure_var('RELH_STEP_SCORE',      zeros_f, {'long_name':'SNR-like score of detected step/top-hat for RELH time series'})

    # AIRT
    ensure_var('AIRT_STEP_TYPE',       zeros_i, {'long_name':'Step/Top-hat type for AIRT time series'})
    ensure_var('AIRT_STEP_BIC_GAIN',   zeros_f, {'long_name':'BIC gain over null model for AIRT time series'})
    ensure_var('AIRT_STEP_CENTER_HR',  zeros_f, {'long_name':'Center time (minutes) of detected step/top-hat for AIRT time series'})
    ensure_var('AIRT_STEP_AMPLITUDE',  zeros_f, {'long_name':'Amplitude of detected step/top-hat for AIRT time series'})
    ensure_var('AIRT_STEP_SCORE',      zeros_f, {'long_name':'SNR-like score of detected step/top-hat for AIRT time series'})

    # SST
    ensure_var('SST_STEP_TYPE',        zeros_i, {'long_name':'Step/Top-hat type for SST time series'})
    ensure_var('SST_STEP_BIC_GAIN',    zeros_f, {'long_name':'BIC gain over null model for SST time series'})
    ensure_var('SST_STEP_CENTER_HR',   zeros_f, {'long_name':'Center time (minutes) of detected step/top-hat for SST time series'})
    ensure_var('SST_STEP_AMPLITUDE',   zeros_f, {'long_name':'Amplitude of detected step/top-hat for SST time series'})
    ensure_var('SST_STEP_SCORE',       zeros_f, {'long_name':'SNR-like score of detected step/top-hat for SST time series'})

def putStepInfo(fileName):
    """
    Open a single NetCDF, compute step/top-hat metrics for RELH/AIRT/SST 3 m/1 m
    time series around each QS_TIME index, and write results back to the same file.
    """
    try:
        # Open dataset (no chunks here; reading is modest per file)
        ds = xr.open_dataset(fileName, engine='h5netcdf')

        # Basic sanity checks: required variables present?
        required = [
            ('RELH_TS', dict(HEIGHT=3)),
            ('AIRT_TS', dict(HEIGHT=3)),
            ('SST_TS',  dict(DEPTH=1))
        ]
        for var, sel in required:
            if var not in ds:
                raise KeyError(f"Dataset missing required variable '{var}'.")
            # selection will fail later if coordinate label (HEIGHT/DEPTH) missing

        _ensure_output_vars(ds)

        nT = ds.dims.get('QS_TIME', 0)
        if nT == 0:
            log("No QS_TIME samples found.", level='WARN', location=fileName)
            ds.close()
            return

        # Loop over QuikSCAT matchup indices (QS_TIME is the index dimension)
        for i in range(nT):
            # Extract 1D time series (DataArray) for this index and level
            RELH = ds.RELH_TS.sel(HEIGHT=3).isel(QS_TIME=i)
            AIRT = ds.AIRT_TS.sel(HEIGHT=3).isel(QS_TIME=i)
            SST  = ds.SST_TS.sel(DEPTH=1).isel(QS_TIME=i)

            # Each DA must contain a TIME_DELTA_SEC coordinate for the detector
            for name, da in [('RELH_TS', RELH), ('AIRT_TS', AIRT), ('SST_TS', SST)]:
                if 'TIME_DELTA_SEC' not in da.coords:
                    raise KeyError(f"{name} is missing TIME_DELTA_SEC coordinate.")

            RELH_res = get_step_info(RELH)
            AIRT_res = get_step_info(AIRT)
            SST_res  = get_step_info(SST)

            # Write into pre-created arrays (same 'QS_TIME' length)
            ds['RELH_STEP_TYPE'].values[i]      = RELH_res['type']
            ds['RELH_STEP_BIC_GAIN'].values[i]  = RELH_res['bic_gain']
            ds['RELH_STEP_CENTER_HR'].values[i] = RELH_res['center']     # minutes (see TODO in header)
            ds['RELH_STEP_AMPLITUDE'].values[i] = RELH_res['amplitude']
            ds['RELH_STEP_SCORE'].values[i]     = RELH_res['score']

            ds['AIRT_STEP_TYPE'].values[i]      = AIRT_res['type']
            ds['AIRT_STEP_BIC_GAIN'].values[i]  = AIRT_res['bic_gain']
            ds['AIRT_STEP_CENTER_HR'].values[i] = AIRT_res['center']
            ds['AIRT_STEP_AMPLITUDE'].values[i] = AIRT_res['amplitude']
            ds['AIRT_STEP_SCORE'].values[i]     = AIRT_res['score']

            ds['SST_STEP_TYPE'].values[i]       = SST_res['type']
            ds['SST_STEP_BIC_GAIN'].values[i]   = SST_res['bic_gain']
            ds['SST_STEP_CENTER_HR'].values[i]  = SST_res['center']
            ds['SST_STEP_AMPLITUDE'].values[i]  = SST_res['amplitude']
            ds['SST_STEP_SCORE'].values[i]      = SST_res['score']

        # Save in-place (overwrites)
        tmp = f"{fileName}.tmp"
        ds.to_netcdf(tmp, mode='w', format='NETCDF4', engine='h5netcdf')
        os.replace(tmp, fileName)
        #ds.to_netcdf(fileName, mode='w', format='NETCDF4', engine='h5netcdf')
        log(f"Processed {fileName}", level='OK', location=fileName)
        ds.close()

    except Exception as e:
        log(f"Error opening {fileName}: {e}", level='ERR', location=fileName)
        return

# ============== MAIN =========================================================

def main():
    if len(fileList) == 0:
        log("No files matched the input glob; nothing to do.", level='WARN', location="glob")
        return

    my_tasks = distribute_tasks(fileList)
    if not my_tasks:
        # This rank got no work (common when size > nfiles)
        log("No assigned files for this rank.", level='INFO', location="dispatcher")
        return

    for fileName in my_tasks:
        putStepInfo(fileName)

if __name__ == "__main__":
    main()

