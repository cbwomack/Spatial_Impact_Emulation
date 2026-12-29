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
import os

# ============================================================
# Configuration
# ============================================================
ESM = "MPI-ESM1-2-LR"
VARIABLES = ["tas", "pr", "hurs", "sfcWind"]
N_SAMPLES = 250 

EPPA_PATH_RAW = 'data/EPPA/raw/All_EPPA_Ensembles_Global_CO2eq.xlsx'
EPPA_START_YEAR = 2020
EPPA_START_YEAR_HALF = 2020.5
IS_CSV = False
EPPA_SAVE_NAME = 'EPPA_ensemble_Global_CO2eq'
EPPA_SHEETS = ['Ref','2C_med','1.5C_med']
# ============================================================

processed_dir = "data/emulated/processed/scenario/t_test"
os.makedirs(processed_dir, exist_ok=True)

# Load EPPA ensemble
f, f_emis_dict, f_temp_dict = utils.EPPA_to_FaIR(EPPA_SHEETS, EPPA_PATH_RAW,
                                                 EPPA_START_YEAR, EPPA_START_YEAR_HALF,
                                                 IS_CSV)

# Instantiate emulator
print("Downloading weights and compiling...")
emulator = earthsampler.build_emulator(ESM)
emulator.load()

# Target GMSTs
gmst_ref = np.median(f_temp_dict['Ref'], axis=1)[-1]
gmst_1p5 = np.median(f_temp_dict['1.5C_med'], axis=1)[-1]
gmst_2p0 = np.median(f_temp_dict['2C_med'], axis=1)[-1]

target_scenarios = {
    'Ref': gmst_ref,
    '1.5C': gmst_1p5,
    '2.0C': gmst_2p0
}

# ==========================================
# Run for January
# ==========================================
print("\n--- Emulating January ---")
jan_data = {}
for scenario in target_scenarios:
  raw_dir = f"data/emulated/raw/scenario/EPPA_{scenario}"
  output_file = "anomalies_Jan_2100.nc"
  jan_data[scenario] = utils.generate_scenario_ensembles(emulator, scenario,
                                                         target_scenarios[scenario],
                                                         months=1, output_dir=raw_dir,
                                                         output_file=output_file,
                                                         n_samples=N_SAMPLES)


# Compare Ref to 1.5
ds_jan_ref_15 = utils.compute_and_save_stats(
    jan_data['1.5C'], jan_data['Ref'], gmst_1p5, gmst_ref, month=1,
    output_dir=processed_dir, output_file="regional_stats_jan_ref_vs_1.5.nc"
)

# Compare 1.5 to 2.0
ds_jan_15_20 = utils.compute_and_save_stats(
    jan_data['1.5C'], jan_data['2.0C'], gmst_1p5, gmst_2p0, month=1,
    output_dir=processed_dir, output_file="regional_stats_jan_1.5_vs_2.0.nc"
)

# ==========================================
# Run for July
# ==========================================
print("\n--- Emulating July ---")
jul_data = {}
for scenario in target_scenarios:
  raw_dir = f"data/emulated/raw/scenario/EPPA_{scenario}"
  output_file = "anomalies_Jul_2100.nc"
  jul_data[scenario] = utils.generate_scenario_ensembles(emulator, scenario,
                                                         target_scenarios[scenario],
                                                         months=7, output_dir=raw_dir,
                                                         output_file=output_file,
                                                         n_samples=N_SAMPLES)


# Compare Ref to 1.5
ds_jul_ref_15 = utils.compute_and_save_stats(
    jul_data['1.5C'], jul_data['Ref'], gmst_1p5, gmst_ref, month=7,
    output_dir=processed_dir, output_file="regional_stats_jul_ref_vs_1.5.nc"
)

# Compare 1.5 to 2.0
ds_jul_15_20 = utils.compute_and_save_stats(
    jul_data['1.5C'], jul_data['2.0C'], gmst_1p5, gmst_2p0, month=7,
    output_dir=processed_dir, output_file="regional_stats_jul_1.5_vs_2.0.nc"
)

# ==========================================
# Run for Summer
# ==========================================

print("\n--- Emulating Summer ---")
jja_data = {}
for scenario, gmst in target_scenarios.items():
    processed_dir = f"data/emulated/processed/scenario/EPPA_{scenario}"
    output_file = "absolute_JJA_2100.nc"
    
    jja_data[scenario] = utils.generate_scenario_ensembles(
        emulator=emulator, 
        scenario=scenario,
        gmst=gmst,
        months=[6, 7, 8],
        output_dir=processed_dir,
        output_file=output_file,
        n_samples=N_SAMPLES,
        add_climatology=True
    )

# ==========================================
# Run for Winter
# ==========================================

print("\n--- Emulating Winter ---")
djf_data = {}
for scenario, gmst in target_scenarios.items():
    processed_dir = f"data/emulated/processed/scenario/EPPA_{scenario}"
    output_file = "absolute_DJF_2100.nc"
    
    djf_data[scenario] = utils.generate_scenario_ensembles(
        emulator=emulator, 
        scenario=scenario,
        gmst=gmst,
        months=[12, 1, 2],
        output_dir=processed_dir,
        output_file=output_file,
        n_samples=N_SAMPLES,
        add_climatology=True
    )