# Linking emissions projections with generative emulation to assess compound climate hazards

This repository contains the code used to link the MIT [Emissions Prediction and Policy Analysis (EPPA)](https://cs3.mit.edu/publication/17777) model, the [Finite Amplitude Impulse Response (FaIR)](https://docs.fairmodel.net/) simple climate model, and the [MIT EarthSampler](https://github.com/shahineb/mit-earthsampler) spatial climate emulator to evaluate regional climate sensitivities and compound hazards (wet-bulb heat stress and vapor pressure deficit).

## Repository structure

All code for emulation, analysis, and plotting is written in Python. Emulation uses [MIT EarthSampler](https://github.com/shahineb/mit-earthsampler) (`earthsampler`), a score-based diffusion emulator that runs best on a GPU, and plotting uses [cmcrameri](https://www.fabiocrameri.ch/colourmaps/) colormaps.

### Walkthrough
- `0_EPPA_to_MITEarthSampler_test.ipynb`: End-to-end interactive walkthrough of the EPPA -> FaIR -> MIT EarthSampler pipeline (uses `example_plots.py`).

### Emulation scripts (GPU recommended)
Run these scripts first to generate and checkpoint the emulated datasets (or download the pre-generated outputs from Zenodo once published):
- `1a_emulate_benchmark.py`: Generates 50-member ensembles (2040-2050 and 2090-2100) for the MIT IGSM benchmark comparison.
- `1b_emulate_EPPA_ensemble.py`: Emulates 250-member ensembles for the EPPA `Ref`, `1.5C`, and `2.0C` scenarios in 2100 and computes regional hypothesis tests.
- `1c_run_FaIR_CMIP7.py`: Generates FaIR GMST trajectories (`data/FaIR/outputs/tas_CMIP7_final_MPI.nc`) for the seven ScenarioMIP-CMIP7 marker scenarios using the MPI-ESM1-2-LR FaIR configuration. Downloads harmonized IIASA marker emissions ([Zenodo](https://doi.org/10.5281/zenodo.19825038)) and post-2100 extensions from [chrisroadmap/cmip7-scenariomip](https://github.com/chrisroadmap/cmip7-scenariomip) (tag `1.1.1`) into `data/FaIR/external/`. Run this before the `1c` and `1d` emulation scripts.
- `1c_emulate_CMIP7_wbt.py`: Emulates cumulative wet-bulb degree-days (WBDD > 25°C) over 2000-2300 for the `ML` and `L` scenarios.
- `1c_emulate_CMIP7_wbt_allmonths.py`: Emulates monthly wet-bulb temperature distributions in 2100 across all seven ScenarioMIP-CMIP7 scenarios.
- `1d_emulate_CMIP7_VPD.py`: Emulates CONUS summer/fall VPD (2050 and 2100) and regional summer VPD trajectories (2000-2300).

### Figure notebooks and outputs
- `2_main_figures.ipynb`: Reproduces main-text Figures 2 through 7 from saved emulator outputs.
- `3_appendix_figures.ipynb`: Reproduces Appendix Figures B1 through B4 from saved emulator outputs and `piControl` daily variability statistics.
- `figures/`: All 11 figures used in the manuscript (`fig02` through `fig07` and `figB1` through `figB4b`; Figure 1 is a schematic drawn in LaTeX).
- `utils.py` and `utils_plotting.py`: Shared data processing and plotting functions.

### Scenarios

| Source | Scenarios | Used in |
|---|---|---|
| EPPA | `Ref` (Reference), `1.5C`, `2.0C` | `1a`, `1b`, Figures 2-3, B2-B4 |
| ScenarioMIP-CMIP7 (FaIR) | `H`, `HL`, `M`, `ML`, `L`, `VL`, `LN` (with extensions to 2300) | `1c`, `1d`, Figures 4-7, B1 |

## Environment

You can set up the Python environment with either conda or [uv](https://docs.astral.sh/uv/).

### Option 1: conda
```bash
conda env create -f environment.yaml
conda activate spatial-impact-emulation
```

### Option 2: uv
`pyproject.toml` and `uv.lock` pin the same Python packages as `environment.yaml`.
```bash
bash scripts/setup_uv.sh      # runs `uv sync` and registers a Jupyter kernel
source .venv/bin/activate     # or prefix commands with `uv run`
```
`uv` installs only Python packages. If you also need `cdo`, `eccodes`, or `magics`, load them from your system (for example, `module load cdo`).

Note: `earthsampler` installs top-level `utils` and `datasets` packages, so run scripts and notebooks from the repository root to ensure the local `utils.py` takes precedence.

## Data

Small FaIR and EPPA input files are tracked directly in this repository:
```
data/
├── EPPA/
│   ├── raw/             # Raw EPPA emissions scenarios (.xlsx, .csv)
│   └── processed/       # Per-scenario EPPA CO2-equivalent emissions (.pkl)
├── FaIR/
│   ├── emissions/       # Historical and extension emissions used to drive FaIR
│   ├── fair-parameters/ # Calibrated FaIR parameter sets
│   ├── forcing/         # Volcanic and solar forcing time series
│   ├── external/        # Downloaded CMIP7 emissions and forcing (not tracked)
│   └── outputs/         # FaIR-emulated CMIP7 GMST trajectories (tas_CMIP7_final_MPI.nc)
```

The MIT IGSM baseline fields, `piControl` daily wet-bulb variability file, and raw/processed emulator outputs (~23 GB total) are excluded from GitHub and will be archived in a permanent Zenodo repository upon publication.
