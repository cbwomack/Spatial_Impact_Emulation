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
VARIABLES = ["tas", "pr", "hurs", "sfcWind"]
N_SAMPLES = 50
SCENARIO = "CMIP7_WBT"

THRESHOLD = 25.0
OUTPUT_DIR = os.path.join(base_dir, f"data/emulated/processed/scenario/{SCENARIO}")
OUTPUT_FILE = "cumulative_heat_stress_2000-2300.nc"
# ============================================================

print("Loading CMIP7 data...")
fair_data_path = os.path.join(base_dir, 'data/FaIR/outputs/tas_CMIP7.nc4')
fair_cmip7_tas = xr.load_dataset(fair_data_path)
years = np.arange(2000, 2301)
scenario_names = ['medium-overshoot','low']
scenario_gmst_dict = {s_name: np.median(fair_cmip7_tas.sel(timebounds=years, scenario=s_name)['__xarray_dataarray_variable__'].values, axis=1) for s_name in scenario_names}

print("Downloading weights and compiling...")
emulator = climemu.build_emulator(ESM)
emulator.load()
emulator.compile(n_samples=N_SAMPLES)

print("Emulating cumulative heat stress...")
ds_heat_stress = utils.compute_cumulative_heat_stress(emulator, scenario_gmst_dict, years,
                                                      OUTPUT_DIR, OUTPUT_FILE, threshold=THRESHOLD)

# ============================================================
# Seasonal wet bulb temperature (2100 snapshot, all CMIP7 scenarios)
# ============================================================
SEASONAL_SCENARIO_NAMES = ['high-extension', 'medium-extension', 'medium-overshoot',
                           'low', 'verylow', 'verylow-overshoot']
SEASONAL_YEAR = 2100
SEASONAL_N_SAMPLES = 50
SEASONAL_OUTPUT_FILE = "seasonal_wet_bulb_2100.nc"
# ============================================================

seasonal_gmst_dict = {
    s_name: np.median(fair_cmip7_tas.sel(timebounds=SEASONAL_YEAR, scenario=s_name)['__xarray_dataarray_variable__'].values, axis=0)
    for s_name in SEASONAL_SCENARIO_NAMES
}

print("Emulating seasonal wet bulb temperature...")
ds_seasonal = utils.generate_seasonal_data(emulator, seasonal_gmst_dict, OUTPUT_DIR,
                                           SEASONAL_OUTPUT_FILE, n_samples=SEASONAL_N_SAMPLES)