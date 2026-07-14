# Imports
import climemu
import xarray as xr
import utils

# ============================================================
# Configuration
# ============================================================
ESM = "MPI-ESM1-2-LR"
SCENARIO = "EPPA_Ref"
OUTPUT_DIR = f"data/emulated/raw/scenario/{SCENARIO}"
VARIABLES = ["tas", "pr", "hurs", "sfcWind"]
TARGET_FORCING = ["median"]
TARGET_MONTHS = [1, 7]

EPPA_PATH_RAW = 'data/EPPA/raw/All_EPPA_Ensembles_Global_CO2eq.xlsx'
EPPA_START_YEAR = 2020
EPPA_START_YEAR_HALF = 2020.5
IS_CSV = False
SAVE_NAME = 'EPPA_ensemble_Global_CO2eq'
EPPA_SHEETS = ['Ref','2C_med','1.5C_med']
# ============================================================

# 1. Load EPPA ensemble
f, f_emis_dict, f_temp_dict = utils.EPPA_to_FaIR(EPPA_SHEETS, EPPA_PATH_RAW,
                                                 EPPA_START_YEAR, EPPA_START_YEAR_HALF,
                                                 IS_CSV)

# 2. Spatial emulation

# Instantiate emulator
emulator = climemu.build_emulator(ESM)
n_samples = 50 # No. ensemble members to generate at each emulator call

# 3. Aggregate to IPCC regional scales

# 4. Statistical analysis