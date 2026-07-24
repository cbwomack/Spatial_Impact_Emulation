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