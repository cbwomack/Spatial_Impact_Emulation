# ============================================================
# Author: Christopher B. Womack
# Coding assistance provided by Gemini Neon and Claude Opus 5.5.
# Responsibility for the final manuscript/code lies entirely with the authors.
# GAI tools are not listed as authors and do not bear responsibility for the
# final outcomes.
# ============================================================
"""
Runs FaIR for the seven final ScenarioMIP-CMIP7 marker scenarios with the
MPI-ESM1-2-LR configuration of the EPPA pathway, and writes the GMST that the
CMIP7 emulation scripts read (utils.CMIP7_GMST_PATH).

Emissions: history from chrisroadmap/cmip7-scenariomip, final IIASA marker
emissions from 2023 to 2100, and indicative extensions after 2100 (see
utils.build_cmip7_emissions). The inputs are downloaded once, with pinned
hashes, into data/FaIR/external/. That folder is gitignored, because the IIASA
license does not allow redistribution.
"""

# Imports
import os
import subprocess

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pooch
import xarray as xr

import utils

# ============================================================
# Configuration
# ============================================================
REPO_TAG = '1.1.1'
REPO_URL = f'https://raw.githubusercontent.com/chrisroadmap/cmip7-scenariomip/{REPO_TAG}/data/fair-inputs'
IIASA_URL = 'https://zenodo.org/records/19825038/files'
EXTERNAL_DIR = 'data/FaIR/external'
INPUTS = {
    'emissions': (f'{REPO_URL}/emissions_1750-2500.csv', 'md5:bc02dada5adb653e678515094b7ec434',
                  f'cmip7-scenariomip-{REPO_TAG}'),
    'forcing': (f'{REPO_URL}/volcanic_solar.csv', 'md5:8569dc914a3a9315c8fe088f5d000994',
                f'cmip7-scenariomip-{REPO_TAG}'),
    'iiasa': (f'{IIASA_URL}/ScenarioMIP_emissions_marker_scenarios_v0.2.xlsx?download=1',
              'md5:de849eb901770cb11e74a6ceb28a066d', 'iiasa-scenariomip-v0.2'),
}
SCENARIOS = ['VL', 'LN', 'L', 'ML', 'M', 'H', 'HL']
COLORS = {'HL': '#E744F6', 'H': '#a41212', 'M': '#fc7b03', 'ML': '#dec820',
          'L': '#20A359', 'LN': '#22e5db', 'VL': '#16188F'}
MODEL = 'MPI-ESM1-2-LR'
SPLICE_YEAR = 2023
BLEND_YEARS = 50
SEAM_SPECIES = ['CO2 FFI', 'CO2 AFOLU', 'CH4', 'N2O', 'Sulfur', 'BC', 'OC', 'NOx', 'VOC', 'NH3', 'CO']
CHECK_FIG = 'Figures/Revised/checks/cmip7_final_inputs.png'
# ============================================================

# 1. Inputs (downloaded once, hash-checked on every run)
paths = {}
for key, (url, known_hash, subdir) in INPUTS.items():
    fname = os.path.basename(url.split('?')[0])
    paths[key] = pooch.retrieve(url, known_hash=known_hash, fname=fname,
                                path=os.path.join(EXTERNAL_DIR, subdir), progressbar=False)

leaked = subprocess.run(['git', 'status', '--porcelain', '--', EXTERNAL_DIR],
                        capture_output=True, text=True, check=True).stdout
if leaked:
    raise RuntimeError(f"{EXTERNAL_DIR} must stay untracked:\n{leaked}")

# 2. Emissions: history + final markers + blended extensions
df_repo = pd.read_csv(paths['emissions'])
df_emis = utils.build_cmip7_emissions(paths['emissions'], paths['iiasa'], SPLICE_YEAR, BLEND_YEARS)

# Seam between the repo history and the IIASA harmonisation year
seam_col = f"{SPLICE_YEAR}.5"
seam = (df_emis[seam_col] - df_repo[seam_col]).abs() / df_repo[seam_col].abs()
seam = seam[df_repo['variable'].isin(SEAM_SPECIES)]
print(f"Largest {SPLICE_YEAR} difference to repo history (main species): "
      f"{100 * seam.max():.2f}% ({df_repo.loc[seam.idxmax(), 'variable']})")

# 3. FaIR with the MPI-ESM1-2-LR configuration
f = utils.run_fair_cmip7(df_emis, paths['forcing'], SCENARIOS, model=MODEL)

emitted = [s for s in f.species if f.properties_df.loc[s, 'input_mode'] == 'emissions']
n_nan = int(np.isnan(f.emissions.sel(specie=emitted).values).sum())
if n_nan:
    raise RuntimeError(f"{n_nan} NaN values in the emitted species")

gmst = f.temperature.sel(layer=0, config=MODEL, drop=True).transpose('timebounds', 'scenario')
gmst.name = 'gmst'
gmst.attrs = {
    'units': 'degC',
    'long_name': f'FaIR GMST anomaly relative to {int(f.timebounds[0])} ({MODEL} configuration)',
    'emissions_history': f'chrisroadmap/cmip7-scenariomip {REPO_TAG}, emissions_1750-2500.csv '
                         f'({INPUTS["emissions"][1]}), before {SPLICE_YEAR}',
    'emissions_markers': f'IIASA ScenarioMIP-CMIP7 harmonized and infilled marker emissions v0.2, '
                         f'doi:10.5281/zenodo.19825038 ({INPUTS["iiasa"][1]}), {SPLICE_YEAR}-2100',
    'emissions_extensions': f'cmip7-scenariomip {REPO_TAG} extensions after 2100, shifted to the IIASA '
                            f'2100 values; shift falls linearly to zero over {BLEND_YEARS} years',
    'forcing': f'cmip7-scenariomip {REPO_TAG} volcanic_solar.csv ({INPUTS["forcing"][1]})',
    'species': 'FaIR default species without NOx aviation and contrails',
}
os.makedirs(os.path.dirname(utils.CMIP7_GMST_PATH), exist_ok=True)
gmst.to_dataset().to_netcdf(utils.CMIP7_GMST_PATH)
print(f"GMST written to {utils.CMIP7_GMST_PATH}")

print(f"\n{'':4s}{'2050':>7s}{'2100':>7s}{'2300':>7s}{'peak':>7s}  (2000-2300)")
for s in SCENARIOS:
    ts = gmst.sel(scenario=s)
    window = ts.sel(timebounds=slice(2000, 2300))
    print(f"{s:4s}{float(ts.sel(timebounds=2050)):7.2f}{float(ts.sel(timebounds=2100)):7.2f}"
          f"{float(ts.sel(timebounds=2300)):7.2f}{float(window.max()):7.2f}  "
          f"({int(window.timebounds[int(window.argmax('timebounds'))])})")

# 4. Check figure: the blend after 2100 (solid) against the repo extensions (dotted)
years = np.arange(2000, 2301)
cols = [f"{y}.5" for y in years]
fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
for ax, specie, scale, label in zip(axes.flat[:3], ['CO2 FFI', 'CH4', 'Sulfur'], [1e-3, 1, 1],
                                    ['CO$_2$ FFI (Gt CO$_2$ yr$^{-1}$)', 'CH$_4$ (Mt yr$^{-1}$)',
                                     'SO$_2$ (Mt yr$^{-1}$)']):
    for s in SCENARIOS:
        sel = (df_emis['scenario'] == s) & (df_emis['variable'] == specie)
        ax.plot(years, df_emis.loc[sel, cols].values.ravel() * scale, color=COLORS[s], label=s)
        ax.plot(years, df_repo.loc[sel, cols].values.ravel() * scale, color=COLORS[s], ls=':', lw=1)
    ax.axvspan(2100, 2100 + BLEND_YEARS, color='0.9', zorder=0)
    ax.set_ylabel(label)
for s in SCENARIOS:
    axes[1, 1].plot(years, gmst.sel(scenario=s, timebounds=years), color=COLORS[s], label=s)
axes[1, 1].set_ylabel(f'GMST relative to {int(f.timebounds[0])} (°C)')
axes[0, 0].legend(ncol=2)
for ax in axes.flat:
    ax.set_xlim(years[0], years[-1])
    ax.grid(alpha=0.3)
os.makedirs(os.path.dirname(CHECK_FIG), exist_ok=True)
fig.savefig(CHECK_FIG, dpi=150)
print(f"Check figure written to {CHECK_FIG}")
