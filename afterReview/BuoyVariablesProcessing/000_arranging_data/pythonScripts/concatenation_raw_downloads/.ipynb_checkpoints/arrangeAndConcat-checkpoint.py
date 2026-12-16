# concat.py
"""
Concatenate TAO buoy files by position and variable.

For TAO buoy files like:
    TAO_T0N95W_PM920A-20100802_D_SST_10min.nc

this script will:

  1. Parse the buoy's lat/lon from the filename (e.g. T0N95W → T_00N_095W).
  2. Group all files by position prefix (e.g. T_00N_095W).
  3. Create a folder named after the prefix under ROOT_DIR/VAR/.
  4. Move the files for that position into the folder (TAO_* → T_00N_095W/).
  5. Concatenate them along the TIME dimension into a single NetCDF
     per prefix and variable, named like:

       T_00N_095W_concatenated_2007-01-01T00:00:00_2020-12-31T23:50:00_WIND.nc

If you add new per-file data later and re-run this script, it will:

  * Move any new files into the appropriate prefix folder.
  * For each existing position folder:
      - If a concatenated file exists for that prefix, it is skipped.
      - Otherwise, all TAO files in that folder are concatenated.
"""

import re
import shutil
from pathlib import Path
import argparse

from TAO_utils import parse_prefix

import xarray as xr


# ---------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------

parser = argparse.ArgumentParser()
parser.add_argument('--var', type=str, default='WIND', help='variable name (e.g. WIND, SST)')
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
# (per-file and concatenated both match this; we'll explicitly ignore concatenated ones)
FILE_GLOB = f"TAO_*_*_{VARNAME}*.nc"


# ---------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------
def concat_position_folder(folder: Path, prefix: str):
    """
    Given a folder containing TAO NetCDF files for one buoy position and
    one variable, open them all and concatenate along TIME into a single
    NetCDF file.

    Behavior
    --------
    - If a concatenated file for this prefix and variable already exists
      in the folder (matching '{prefix}_concatenated_*_{VARNAME}.nc'), the
      function prints a message and returns without re-concatenating.
    - Otherwise, it:
        * gathers all matching 'TAO_*_*_{VARNAME}*.nc' files in the folder
          that do NOT contain '_concatenated_' in the name,
        * concatenates them along the TIME dimension,
        * sorts by TIME,
        * writes a new concatenated file named:

            '{prefix}_concatenated_{startISO}_{endISO}_{VARNAME}.nc'
    """
    # Check for existing concatenated file(s) for this prefix + variable
    existing_concat = sorted(folder.glob(f"{prefix}_concatenated_*_{VARNAME}.nc"))
    if existing_concat:
        print(f"  [SKIP] Concatenated file already exists for {prefix}:")
        for f in existing_concat:
            print(f"        {f.name}")
        return

    # Collect per-file TAO NetCDFs in this folder for this var,
    # but exclude already-concatenated files (defensive)
    nc_files = sorted(
        f for f in folder.glob(FILE_GLOB)
        if "_concatenated_" not in f.name
    )

    if not nc_files:
        print(f"  [WARN] No TAO .nc files found in {folder} for {prefix}")
        return

    print(f"  Concatenating {len(nc_files)} files for {prefix}:")
    for f in nc_files:
        print(f"    - {f.name}")

    # Open each file individually, then concat along TIME
    ds_list = []
    for f in nc_files:
        # chunks=None => no dask; fully in-memory, typically fine for a single buoy
        ds = xr.open_dataset(f, decode_times=True, chunks=None)
        ds_list.append(ds)

    ds_combined = xr.concat(
        ds_list,
        dim="TIME",
        data_vars="minimal",  # variables that share names are concatenated
        coords="minimal",     # only coords common to all files
        compat="override",    # ignore minor attr differences
        join="outer",         # be tolerant if time ranges differ slightly
    )

    # Close individual datasets to free resources
    for ds in ds_list:
        ds.close()

    # Sort by TIME just to be safe
    ds_combined = ds_combined.sortby("TIME")

    # Extract start and end times as ISO strings
    start_time = ds_combined["TIME"].values[0]
    end_time   = ds_combined["TIME"].values[-1]

    # Convert np.datetime64 to ISO-like strings
    start_str = str(start_time).split('.')[0]  # 'YYYY-MM-DDTHH:MM:SS'
    end_str   = str(end_time).split('.')[0]

    print(f"    TIME range: {start_str} -> {end_str}")

    # Build output filename
    out_name = f"{prefix}_concatenated_{start_str}_{end_str}_{VARNAME}.nc"
    out_path = folder / out_name

    print(f"  Writing concatenated file -> {out_path}")
    ds_combined.to_netcdf(out_path, unlimited_dims="TIME")
    ds_combined.close()


# ---------------------------------------------------------------------
# MAIN LOGIC
# ---------------------------------------------------------------------
def main():
    print(f"Scanning directory: {ROOT_DIR}")

    # -----------------------------------------------------------------
    # Step 1: handle existing position folders (already moved files)
    # -----------------------------------------------------------------
    # e.g., ROOT_DIR/T_00N_095W, ROOT_DIR/T_08S_110W, ...
    position_dirs = sorted(
        d for d in ROOT_DIR.iterdir()
        if d.is_dir() and d.name.startswith("T_")
    )

    if position_dirs:
        print(f"Found {len(position_dirs)} existing position folders. "
              f"Checking for concatenation...")
        for folder in position_dirs:
            prefix = folder.name
            print(f"\n=== Existing folder: {prefix} ===")
            concat_position_folder(folder, prefix)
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

    # For each prefix: create folder (if needed), move files, then (maybe) concat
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

        # After moving, ensure concatenation for this prefix (if not already done)
        concat_position_folder(folder, prefix)

    print("\nAll done.")


if __name__ == "__main__":
    main()
