# ============================================================
# Author: Christopher B. Womack
# Coding assistance provided by Gemini Neon and Claude Opus 5.5.
# Responsibility for the final manuscript/code lies entirely with the authors.
# GAI tools are not listed as authors and do not bear responsibility for the
# final outcomes.
# ============================================================

# Imports
import earthsampler
import numpy as np
import utils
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
SCENARIO = "CMIP7_final_WBT"

THRESHOLD = 25.0
OUTPUT_DIR = os.path.join(base_dir, f"data/emulated/processed/scenario/{SCENARIO}")
OUTPUT_FILE = "cumulative_heat_stress_2000-2300.nc"
# ============================================================

print("Loading CMIP7 data...")
years = np.arange(2000, 2301)
scenario_names = ['ML', 'L']
scenario_gmst_dict = utils.load_cmip7_gmst(scenario_names, years)

print("Downloading weights and compiling...")
emulator = earthsampler.build_emulator(ESM)
emulator.load()
emulator.compile(n_samples=N_SAMPLES)

print("Emulating cumulative heat stress...")
ds_heat_stress = utils.compute_cumulative_heat_stress(emulator, scenario_gmst_dict, years,
                                                      OUTPUT_DIR, OUTPUT_FILE, threshold=THRESHOLD)

# The 2100 wet-bulb samples for all scenarios come from 1c_emulate_CMIP7_wbt_allmonths.py