# ============================================================
# Author: Christopher B. Womack
# Coding assistance provided by Gemini Neon and Claude Opus 5.5.
# Responsibility for the final manuscript/code lies entirely with the authors.
# GAI tools are not listed as authors and do not bear responsibility for the
# final outcomes.
# ============================================================

# Imports
import earthsampler
import xarray as xr
import utils

# ============================================================
# Configuration
# ============================================================
ESM = "MPI-ESM1-2-LR"
SCENARIO = "EPPA_Ref"
OUTPUT_DIR = f"data/emulated/raw/scenario/{SCENARIO}"
PROCESSED_DIR = f"data/emulated/processed/scenario/{SCENARIO}"
VARIABLES = ["tas", "pr", "hurs", "sfcWind"]
TARGET_FORCING = [1]
TARGET_MONTHS = [i for i in range(1, 13)]
ADD_CLIMATOLOGY = True
# ============================================================

# Instantiate emulator
emulator = earthsampler.build_emulator(ESM)
n_samples = 50 # No. ensemble members to generate at each emulator call

print("Downloading weights and compiling...")
emulator.load()
emulator.compile(n_samples=n_samples)

# Calculate global annual anomaly for 2040-2050 and run emulator
ds = xr.open_dataset(f'data/downscaled/processed/scenario/{SCENARIO}/benchmark_2040_2050_tas.nc')
gmst_2040_2050 = utils.get_global_annual_anomaly(ds, 'tas', emulator)
target_years = [i + 2040 for i in range(11)]
gmst_dict_2040_2050 = {i + 2040 : gmst_2040_2050[i] for i in range(11)}
gmst_dict_2040_2050_input = {TARGET_FORCING[0] : gmst_dict_2040_2050}

output_file = "anomalies_benchmark_2040_2050.nc"
print("Emulating output for 2040 - 2050...")
utils.generate_emulated_data(emulator, gmst_dict_2040_2050_input,
                             ESM, SCENARIO, OUTPUT_DIR, output_file,
                             target_years, TARGET_FORCING, TARGET_MONTHS,
                             VARIABLES, add_climatology=ADD_CLIMATOLOGY)

# Calculate global annual anomaly for 2090-2100 and run emulator
ds = xr.open_dataset(f'data/downscaled/processed/scenario/{SCENARIO}/benchmark_2090_2100_tas.nc')
gmst_2090_2100 = utils.get_global_annual_anomaly(ds, 'tas', emulator)
target_years = [i + 2090 for i in range(11)]
gmst_dict_2090_2100 = {i + 2090: gmst_2090_2100[i] for i in range(11)}
gmst_dict_2090_2100_input = {TARGET_FORCING[0] : gmst_dict_2090_2100}

output_file = "anomalies_benchmark_2090_2100.nc"
print("Emulating output for 2090 - 2100...")
utils.generate_emulated_data(emulator, gmst_dict_2090_2100_input,
                             ESM, SCENARIO, OUTPUT_DIR, output_file,
                             target_years, TARGET_FORCING, TARGET_MONTHS,
                             VARIABLES, add_climatology=ADD_CLIMATOLOGY)

# Process outputs for comparison to benchmark data
output_file_emulated = "benchmark_emulated_2040_2050.nc"
output_file_base = "benchmark_baseline_2040_2050.nc"
emulator_path = f"data/emulated/raw/scenario/{SCENARIO}/anomalies_benchmark_2040_2050.nc"
baseline_path = f"data/downscaled/processed/scenario/{SCENARIO}/benchmark_2040_2050"
utils.process_benchmark_data(emulator_path, baseline_path, PROCESSED_DIR, output_file_emulated, output_file_base)

output_file_emulated = "benchmark_emulated_2090_2100.nc"
output_file_base = "benchmark_baseline_2090_2100.nc"
emulator_path = f"data/emulated/raw/scenario/{SCENARIO}/anomalies_benchmark_2090_2100.nc"
baseline_path = f"data/downscaled/processed/scenario/{SCENARIO}/benchmark_2090_2100"
utils.process_benchmark_data(emulator_path, baseline_path, PROCESSED_DIR, output_file_emulated, output_file_base)
