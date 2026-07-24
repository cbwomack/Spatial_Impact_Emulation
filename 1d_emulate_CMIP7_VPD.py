# ============================================================
# Author: Christopher B. Womack
# Coding assistance provided by Claude Sonnet 5 and Gemini 3.1 Pro.
# Responsibility for the final manuscript/code lies entirely with the authors.
# GAI tools are not listed as authors and do not bear responsibility for the
# final outcomes.
# ============================================================

# Imports
import climemu
import numpy as np
import utils
import xarray as xr
import os, sys

# Change base directory for scheduling
base_dir = os.path.dirname(os.path.abspath(__file__))
if base_dir not in sys.path:
    sys.path.append(base_dir)

# ============================================================
# Configuration
# ============================================================
ESM = "MPI-ESM1-2-LR"
SCENARIO = "CMIP7_VPD"
OUTPUT_DIR = os.path.join(base_dir, f"data/emulated/processed/scenario/{SCENARIO}")

GRID_SCENARIO_NAMES = ['high-extension', 'verylow-overshoot']
GRID_YEARS = [2050, 2100]
GRID_N_SAMPLES = 100
GRID_OUTPUT_FILE = "fire_weather_grid_2050-2100.nc"

TIMESERIES_SCENARIO = 'high-extension'
TIMESERIES_YEARS = np.arange(2000, 2301)
TIMESERIES_N_SAMPLES = 50
TIMESERIES_OUTPUT_FILE = "regional_vpd_timeseries_2000-2300.nc"
# ============================================================

print("Loading CMIP7 data...")
fair_data_path = os.path.join(base_dir, 'data/FaIR/outputs/tas_CMIP7.nc4')
fair_cmip7_tas = xr.load_dataset(fair_data_path)

print("Downloading weights and compiling...")
emulator = climemu.build_emulator(ESM)
emulator.load()

# ==========================================
# CONUS fire-weather grid (VPD)
# ==========================================
grid_gmst_dict = {
    s_name: np.median(fair_cmip7_tas.sel(timebounds=GRID_YEARS, scenario=s_name)['__xarray_dataarray_variable__'].values, axis=1)
    for s_name in GRID_SCENARIO_NAMES
}

emulator.compile(n_samples=GRID_N_SAMPLES)
print("Emulating CONUS fire-weather grid...")
ds_fire_grid = utils.generate_fire_weather_grid(emulator, grid_gmst_dict, GRID_YEARS,
                                                OUTPUT_DIR, GRID_OUTPUT_FILE)

# ==========================================
# Regional VPD time series
# ==========================================
timeseries_gmst = np.median(fair_cmip7_tas.sel(timebounds=TIMESERIES_YEARS, scenario=TIMESERIES_SCENARIO)['__xarray_dataarray_variable__'].values, axis=1)

emulator.compile(n_samples=TIMESERIES_N_SAMPLES)
print("Emulating regional VPD time series...")
ds_regional_vpd = utils.generate_regional_vpd_timeseries(emulator, timeseries_gmst, TIMESERIES_YEARS,
                                                         OUTPUT_DIR, TIMESERIES_OUTPUT_FILE)
