#!/usr/bin/env python3
"""
Extract deployment coverage dates from TAO buoy NetCDF files and write
a small summary NetCDF per position.

For each position folder, e.g. ROOT_DIR/WIND/T_00N_095W, this script:

  * Scans all TAO_*_*_{VARNAME}*.nc files in that folder (excluding any
    previously generated *_deployments_{VARNAME}.nc files).
  * Reads the global attributes 'time_coverage_start' and
    'time_coverage_end' from each file.
  * Stores them, along with the filename, into a compact Dataset:

        dims: file
        coords:
          file: list of filenames
        data_vars:
          coverage_start[file]
          coverage_end[file]

  * Writes that dataset to:

        {prefix}_deployments_{VARNAME}.nc

It also handles "loose" TAO files directly under ROOT_DIR/VAR by
grouping them by position prefix and moving them into per-position
folders before generating deployments.
"""

import shutil
from pathlib import Path
import argparse
import numpy as np

import xarray as xr

from TAO_utils import parse_prefix


# ---------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------

parser = argparse.ArgumentParser()
parser.add_argument(
    '--var',
    type=str,
    default='WIND',
    help='variable name (e.g. WIND, SST)'
)
args = parser.parse_args()
VARNAME = args.var

# Directory where your TAO files live, organized by variable
ROOT_DIR = (
    Path("/srv/data2/srai_poseidon/srai_poseidon/observation/SatelliteVsBuoy"
         "/downloads/Buoy/TAO_data/extracted")
    .resolve()
    / VARNAME
)

# Pattern to match TAO NetCDF files for this variable
# (per-file and deployment summary both match this; we explicitly ignore summaries)
FILE_GLOB = f"TAO_*_*_{VARNAME}*.nc"


# ---------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------
def get_coverage_start_end(ds: xr.Dataset):
    """
    Extract coverage start/end times from a TAO NetCDF dataset.

    Tries to read them from global attributes:
        ds.attrs['time_coverage_start']
        ds.attrs['time_coverage_end']

    and converts them to numpy.datetime64.

    Returns
    -------
    coverage_start, coverage_end : np.datetime64
    """
    # Try attributes first (most common for TAO)
    try:
        t_start = ds.attrs["time_coverage_start"]
        t_end   = ds.attrs["time_coverage_end"]
    except KeyError:
        # Fallback: try as variables (less common)
        try:
            t_start = ds["time_coverage_start"].item()
            t_end   = ds["time_coverage_end"].item()
        except Exception as e:
            raise KeyError(
                "Could not find 'time_coverage_start'/'time_coverage_end' "
                "in dataset attributes or variables."
            ) from e

    coverage_start = np.datetime64(str(t_start).replace('Z', '+00:00'))
    coverage_end   = np.datetime64(str(t_end).replace('Z', '+00:00'))

    return coverage_start, coverage_end


def get_deployments_in_position_folder(folder: Path, prefix: str):
    """
    For a given position folder (e.g., ROOT_DIR/WIND/T_00N_095W) and
    prefix (e.g., 'T_00N_095W'), collect deployment coverage dates from
    all TAO files for this variable and write them to a summary NetCDF.

    Behavior
    --------
    - If a deployments file for this prefix and variable already exists
      in the folder (matching '{prefix}_deployments_{VARNAME}.nc'), the
      function prints a message and returns without recomputing.
    - Otherwise, it:
        * gathers all matching 'TAO_*_*_{VARNAME}*.nc' files in the folder
          that do NOT contain '_deployments_' in the name,
        * reads 'time_coverage_start' and 'time_coverage_end'
          from each file,
        * writes a new deployments summary file named:

            '{prefix}_deployments_{VARNAME}.nc'
    """
    # Check for existing deployments file for this prefix + variable
    existing_deployments = sorted(folder.glob(f"{prefix}_deployments_{VARNAME}.nc"))
    if existing_deployments:
        print(f"  [SKIP] Deployments file already exists for {prefix}:")
        for f in existing_deployments:
            print(f"        {f.name}")
        return

    # Collect per-file TAO NetCDFs in this folder for this var,
    # but exclude any deployments summary files (defensive)
    nc_files = sorted(
        f for f in folder.glob(FILE_GLOB)
        if "_deployments_" not in f.name
    )

    if not nc_files:
        print(f"  [WARN] No TAO .nc files found in {folder} for {prefix}")
        return

    print(f"  Getting coverage dates from {len(nc_files)} files for {prefix}:")
    for f in nc_files:
        print(f"    - {f.name}")

    filenames = []
    list_coverage_start = []
    list_coverage_end = []

    # Read coverage dates from each file
    for f in nc_files:
        ds = xr.open_dataset(f, decode_times=True, chunks=None)
        try:
            coverage_start, coverage_end = get_coverage_start_end(ds)
        except KeyError as e:
            print(f"[WARN] Skipping file (no coverage attrs): {f.name}")
            print(f"       Reason: {e}")
            ds.close()
            continue

        list_coverage_start.append(coverage_start)
        list_coverage_end.append(coverage_end)
        filenames.append(f.name)
        ds.close()

    if not filenames:
        print(f"  [WARN] No valid coverage info found for {prefix}, skipping deployments file.")
        return

    # Build small summary dataset
    wds = xr.Dataset(
        data_vars={
            "coverage_start": (["file"], np.array(list_coverage_start)),
            "coverage_end":   (["file"], np.array(list_coverage_end)),
        },
        coords={
            "file": filenames  # String coordinate labels
        },
    )

    # Sort by coverage_start

    wds = wds.sortby('coverage_start')

    # Build output filename
    out_name = f"{prefix}_deployments_{VARNAME}.nc"
    out_path = folder / out_name

    print(f"  Writing deployments file -> {out_path}")
    wds.to_netcdf(out_path, unlimited_dims="file")
    wds.close()


# ---------------------------------------------------------------------
# MAIN LOGIC
# ---------------------------------------------------------------------
def main():
    print(f"Scanning directory: {ROOT_DIR}")

    # -----------------------------------------------------------------
    # Step 1: handle existing position folders (already moved files)
    # -----------------------------------------------------------------
    # e.g., ROOT_DIR/WIND/T_00N_095W, ROOT_DIR/WIND/T_08S_110W, ...
    position_dirs = sorted(
        d for d in ROOT_DIR.iterdir()
        if d.is_dir() and d.name.startswith("T_")
    )

    if position_dirs:
        print(f"Found {len(position_dirs)} existing position folders. "
              f"Computing deployments...")
        for folder in position_dirs:
            prefix = folder.name
            print(f"\n=== Existing folder: {prefix} ===")
            get_deployments_in_position_folder(folder, prefix)
    else:
        print("No existing position folders found under ROOT_DIR.")

    # -----------------------------------------------------------------
    # Step 2: handle any loose TAO files directly under ROOT_DIR
    # -----------------------------------------------------------------
    all_files = sorted(ROOT_DIR.glob(FILE_GLOB))

    if not all_files:
        print("\nNo loose TAO files in ROOT_DIR to organize.")
        print("\nAll done.")
        return

    print(f"\nFound {len(all_files)} loose TAO files in ROOT_DIR matching '{FILE_GLOB}'.")

    # Group files by prefix derived from TAO filenames
    prefix_to_files = {}
    for f in all_files:
        try:
            prefix = parse_prefix(f)
        except ValueError as e:
            print(f"[WARN] Skipping file with unrecognized naming pattern: {f.name}")
            print(f"       Reason: {e}")
            continue

        prefix_to_files.setdefault(prefix, []).append(f)

    print(f"Loose files correspond to {len(prefix_to_files)} positions (prefixes).")

    # For each prefix: create folder (if needed), move files, then compute deployments
    for prefix, files in prefix_to_files.items():
        print(f"\n=== Handling loose files for prefix: {prefix} ===")
        folder = ROOT_DIR / prefix
        folder.mkdir(exist_ok=True)

        # Move files into folder
        for f in files:
            target = folder / f.name
            if f.resolve() == target.resolve():
                # already in place
                continue
            print(f"  Moving {f.name} -> {target}")
            shutil.move(str(f), str(target))

        # After moving, ensure deployments summary for this prefix (if not already done)
        get_deployments_in_position_folder(folder, prefix)

    print("\nAll done.")


if __name__ == "__main__":
    main()
