# ============================================================
# Author: Christopher B. Womack
# Coding assistance provided by Gemini Neon and Claude Opus 5.5.
# Responsibility for the final manuscript/code lies entirely with the authors.
# GAI tools are not listed as authors and do not bear responsibility for the
# final outcomes.
# ============================================================
"""
Generates wet-bulb temperature samples for all 12 months at the 2100 GMST of
each ScenarioMIP-CMIP7 scenario (FaIR, MPI-ESM1-2-LR configuration; see
1c_run_FaIR_CMIP7.py), so that the regional distributions in Fig. 5 can use
each region's own peak three-month season.
"""

# Imports
import os
import time

import earthsampler

import utils

# ============================================================
# Configuration
# ============================================================
ESM = "MPI-ESM1-2-LR"
N_SAMPLES = 50
SEED = 2100
YEAR = 2100
SCENARIO_NAMES = ['H', 'HL', 'M', 'ML', 'L', 'VL', 'LN']
OUTPUT_DIR = "data/emulated/processed/scenario/CMIP7_final_WBT"
OUTPUT_FILE = "seasonal_wet_bulb_2100_allmonths.nc"
# ============================================================

gmst_dict = {s: float(v) for s, v in utils.load_cmip7_gmst(SCENARIO_NAMES, YEAR).items()}
print(f"GMST {YEAR}: {gmst_dict}")

emulator = earthsampler.build_emulator(ESM)
emulator.load()

t0 = time.perf_counter()
utils.generate_seasonal_data(emulator, gmst_dict, OUTPUT_DIR, OUTPUT_FILE, n_samples=N_SAMPLES,
                             target_months=list(range(1, 13)), seed=SEED)
print(f"Done in {time.perf_counter() - t0:.0f} s: {os.path.join(OUTPUT_DIR, OUTPUT_FILE)}")
