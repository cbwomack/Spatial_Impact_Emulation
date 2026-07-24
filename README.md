# Assessing spatially explicit sensitivities to scenario uncertainty through climate emulation

In this repository, you'll find the code used to couple the MIT [Emissions Prediction and Policy Analysis (EPPA)](https://cs3.mit.edu/publication/17777) model, the [Finite Amplitude Impulse Response (FaIR)](https://docs.fairmodel.net/) simple climate model, and the [MIT Earth Sampler](https://github.com/shahineb/climemu) spatial climate emulator to assess how spatially explicit climate impacts respond to scenario uncertainty. We focus on two impact metrics in particular: wet-bulb heat stress and vapor pressure deficit (a fire-weather proxy). This is the companion code to "Assessing spatially explicit sensitivities to scenario uncertainty through climate emulation" (Chapter 3 of my PhD thesis).

# Usage
## Jupyter Notebooks and Code
All code for emulation, evaluation, and plotting is written in Python, split between Jupyter notebooks and `.py` scripts. Emulation itself is handled by the [MIT Earth Sampler](https://github.com/shahineb/climemu) (`climemu`), a score-based diffusion emulator that runs best on a GPU, along with [cmcrameri](https://www.fabiocrameri.ch/colourmaps/) for plotting using accessible color maps.

Start with notebook `0`, which walks through the full EPPA -> FaIR -> MIT Earth Sampler pipeline interactively and end-to-end; it's the best example of how the different pieces of this repo fit together before they're split apart below. From there, each part follows a two-piece pattern: a `.py` script (prefixed `1`) that runs and checkpoints the actual emulation, so it can be scheduled as a batch job and resumed if interrupted, and a companion notebook (prefixed `2`) that loads the results and produces the corresponding figures.

Notebooks and scripts are organized as:
0. Test integration of EPPA, FaIR, and the MIT Earth Sampler emulator end-to-end, as described above.
- `CMIP7`: Generates the FaIR-emulated CMIP7 ScenarioMIP GMST trajectories used in Parts C and D, standing in for the final ScenarioMIP scenarios, which were not yet published at the time of writing. This is copied directly from [Chris Smith's Github](https://github.com/chrisroadmap/cmip7-scenariomip/blob/main/notebooks/scenarios.ipynb).
- Part A (`1a` / `2a`): Benchmarks the MIT Earth Sampler against MIT IGSM (MESM) pattern-scaled outputs.
- Part B (`1b` / `2b`): Emulates a set of EPPA emissions scenarios and computes regional climatological differences between them.
- Part C (`1c` / `2c`): Emulates and evaluates cumulative and seasonal wet-bulb heat stress under approximate CMIP7 ScenarioMIP scenarios.
- Part D (`1d` / `2d`): Emulates and evaluates vapor pressure deficit (VPD) under the same CMIP7 scenarios.

There is also a notebook for the appendix material, which starts with the prefix "appA". The `utils.py` and `utils_plotting.py` files contain the helper functions - data generation and plotting, respectively - required by the notebooks and scripts above, and are organized into sections matching the parts described above. `example_plots.py` holds a couple of one-off plotting functions used only by notebook `0`.

### Scenarios
Two distinct scenario sets are used across this work:

| Source | Scenarios | Used in |
|---|---|---|
| EPPA | `Ref` (business as usual), `1.5C`, `2.0C` (policies consistent with 1.5/2.0°C of warming by 2100) | Parts A, B |
| CMIP7 ScenarioMIP (FaIR-emulated) | `high-extension`, `medium-extension`, `medium-overshoot`, `low`, `verylow`, `verylow-overshoot` | Parts C, D |

## Environment
This repo was developed against the conda environment specified in `environment.yaml`. Note that emulation requires a GPU (CUDA) to run in a reasonable amount of time. <a href="https://conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html#activating-an-environment">See this tutorial for instructions on loading an environment from a .yml.</a>

## Data
The FaIR and EPPA inputs are included directly in this repository, and are laid out as follows:
```
data/
├── EPPA/
│   ├── raw/             # Raw EPPA emissions scenarios (.xlsx, .csv)
│   └── processed/       # Per-scenario EPPA -> CO2-equivalent emissions (.pkl)
└── FaIR/
    ├── emissions/        # Historical + extension emissions used to drive FaIR
    ├── fair-parameters/  # Calibrated/constrained FaIR parameter sets
    ├── forcing/          # Volcanic + solar forcing time series
    └── outputs/          # FaIR-emulated CMIP7 GMST trajectories (tas_CMIP7.nc4)
```

The IGSM baseline, along with both raw and processed emulator output (~23 GB total), are excluded from this repository, as the files are far larger than recommended to store on GitHub. This data will instead be uploaded to Zenodo for publication.
