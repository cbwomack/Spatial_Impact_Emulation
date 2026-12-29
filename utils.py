# ============================================================
# Author: Christopher B. Womack
# Coding assistance provided by Gemini Neon and Claude Opus 5.5.
# Responsibility for the final manuscript/code lies entirely with the authors.
# GAI tools are not listed as authors and do not bear responsibility for the
# final outcomes.
# ============================================================

# Core
import numpy as np
import pandas as pd
import xarray as xr

# Standard library
import os
import pickle
import re
from typing import Literal

# I/O
import netCDF4

# Statistics
from scipy import stats

# Geospatial
import regionmask

# Region files (AR6, Natural Earth) live in the repo, so runs need no download
GEO_CACHE_DIR: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "geo_cache")
regionmask.set_options(cache_dir=os.path.join(GEO_CACHE_DIR, "regionmask"))

# Progress bars
from tqdm import tqdm

# FaIR (simple climate model)
from fair import FAIR
from fair.io import read_properties
from fair.interface import fill, initialise

# MIT EarthSampler climate emulator (earthsampler package)
import earthsampler
from earthsampler.emulators.abstractemulator import AbstractEmulator

# ============================================================
# Part A: Benchmarking the MIT Earth Sampler against MIT IGSM outputs
# ============================================================

def get_global_annual_anomaly(
    ds: xr.Dataset,
    variable: str,
    emulator: AbstractEmulator,
) -> np.ndarray:
    """
    Computes the global, ensemble-mean, annual anomaly of `variable` in `ds`
    relative to the emulator's monthly climatology.
    """
    # 1. Get Climatology for the variable
    clim = emulator.climatology[variable]

    # 2. Calculate Anomaly Field
    anom_field = ds[variable].groupby("time.month") - clim

    # 3. Create Spatial Weights (Cosine Latitude)
    weights = np.cos(np.deg2rad(ds.lat))
    weights.name = "weights"

    # 4. Weighted Global Mean
    global_anom = anom_field.weighted(weights).mean(dim=["lat", "lon"])

    # 5. Average over Ensemble Members & Resample to Annual
    annual_anom = global_anom.mean(dim="member").resample(time="YS").mean()

    return annual_anom.values

def generate_emulated_data(
    emulator: AbstractEmulator,
    gmst_dict: dict[int, dict[int, float]],
    esm_name: str,
    scenario: str,
    output_dir: str,
    output_file: str,
    target_years: list[int],
    target_forcing: list[int],
    target_months: list[int],
    variables: list[str] = ["tas", "pr", "hurs", "sfcWind"],
    seed: int = 42,
    add_climatology: bool = False,
) -> None:
    """
    Generates emulated climate trajectories for one or more forcing levels and
    appends them incrementally to a netCDF4 file, resuming from the last
    completed forcing trajectory if the output file already exists. No data is
    returned; all output is saved directly to disk.
    """
    n_years = len(target_years)
    n_members = len(target_forcing)
    n_months = len(target_months)

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, output_file)

    # Resume: check how many trajectories are already written
    done = 0
    if os.path.exists(output_path):
        with xr.open_dataset(output_path) as ds:
            done = ds.sizes.get("forcing", 0)
        print(f"Resuming from trajectory {done + 1} ({done}/{n_members} already written)")

    # Set the RNG and advance past already-written trajectories
    np.random.seed(seed)
    advance_rng(done * n_years * 12)

    # Initialize variable to hold the netCDF4 file handle
    nc = None

    with tqdm(total=n_years * n_members * n_months, initial=done * n_years * n_months) as pbar:
        # Loop over target forcings
        for f in range(done, n_members):
            force = target_forcing[f]
            samples_forcing = []

            # Loop over target years
            for t in range(n_years):
                yr = target_years[t]
                gmst = gmst_dict[force][yr]

                samples_year = []

                # Loop over target months, emulating
                for m in target_months:
                    pbar.set_description(f"{esm_name} | {scenario} | f = {force} | {m:02d}/{yr} | ΔΤ={gmst:.2f}")

                    # Renamed variable to avoid shadowing the 'seed' parameter
                    current_seed = np.random.randint(1e9)

                    samples_month = emulator(gmst=gmst, month=m, seed=current_seed, xarray=True)
                    if add_climatology:
                        clim = emulator.climatology.sel(month=m)
                        for var in variables:
                            samples_month[var] = samples_month[var] + clim[var].values
                    samples_month = samples_month.reset_coords(drop=True) # Ensure assignment
                    samples_year.append(samples_month)
                    _ = pbar.update(1)

                # Combine months
                samples_year_ds = xr.concat(samples_year, dim=pd.Index(target_months, name="month"))
                samples_forcing.append(samples_year_ds)

            # Concatenate across years -> dims (year, month, member, lat, lon)
            samples_forcing_ds = xr.concat(samples_forcing, dim=pd.Index(target_years, name="time"))
            samples_forcing_ds = samples_forcing_ds.transpose("time", "month", "member", "lat", "lon")

            # Append this trajectory to the netCDF4 file
            if nc is None:
                nc = open_appendable_nc(output_path, samples_forcing_ds, variables)

            idx = nc.dimensions["forcing"].size
            nc.variables["forcing"][idx] = force
            for v in variables:
                nc.variables[v][idx, ...] = samples_forcing_ds[v].values
            nc.sync()

            # Explicitly delete the dataset to free memory
            del samples_forcing_ds
            print(f"\n Forcing {force} written to {output_path}")

    if nc is not None:
      nc.close()

def process_benchmark_data(
    emulator_path: str,
    baseline_path: str,
    output_dir: str,
    output_file_emulated: str,
    output_file_base: str,
    deseasonalize: bool = False,
) -> None:
    """
    Loads the raw emulated and baseline datasets, applies unit/NaN patches, and
    computes the mean/std/95th-percentile benchmark metrics for tas, hurs, pr,
    and sfcWind. Saves each set of metrics to its own netCDF file; nothing is
    returned.

    If `deseasonalize` is False, std and p95 pool all (year, month, member)
    samples and include the seasonal cycle. If True, the metrics separate the two sources of variability:
    - `{var}_interannual_std`: std across years at a fixed calendar month and
      member, root-mean-square averaged over months and members.
    - `{var}_spread`: std across members at a fixed year and month (spread
      across realizations), root-mean-square averaged over years and months.
    - `{var}_anom_p95`: 95th percentile of the departures from the monthly
      climatology of the period.
    """
    os.makedirs(output_dir, exist_ok=True)
    output_path_emulated = os.path.join(output_dir, output_file_emulated)
    output_path_base = os.path.join(output_dir, output_file_base)

    vars_to_process = ['tas', 'hurs', 'pr', 'sfcWind']

    # Initialize output containers
    ds_metrics_new = xr.Dataset()
    ds_metrics_base = xr.Dataset()
    # Load full dataset once
    ds_new_raw = xr.open_dataset(emulator_path, chunks={})

    for var in vars_to_process:
        print(f"  > Processing variable: {var}...")

        # --- 1. Load Baseline ---
        base_file = f"{baseline_path}_{var}.nc"
        try:
            ds_base_raw = xr.open_dataset(base_file, chunks={})
            var_data = ds_base_raw[var].load()
            ds_base_raw[var] = var_data.ffill(dim='lon').bfill(dim='lon')

        except FileNotFoundError:
            print(f"ERROR: Could not find {base_file}")
            continue

        # Temperature: K -> C
        if var == 'tas':
            # Baseline
            ds_base_raw = ds_base_raw.copy()
            ds_base_raw[var] = ds_base_raw[var] - 273.15

            # Emulator
            ds_new_raw[var] = ds_new_raw[var] - 273.15

        # --- 3. Compute Metrics ---

        if deseasonalize:
            x_new = ds_new_raw[var]
            if 'forcing' in x_new.dims:
                x_new = x_new.isel(forcing=0, drop=True)
            x_new = x_new.load()
            x_base = split_year_month(ds_base_raw[var]).load()

            for x, ds_out in ((x_new, ds_metrics_new), (x_base, ds_metrics_base)):
                ds_out[f"{var}_mean"] = x.mean(dim=['time', 'month', 'member'])
                ds_out[f"{var}_interannual_std"] = np.sqrt(x.var(dim='time', ddof=1).mean(dim=['month', 'member']))
                ds_out[f"{var}_spread"] = np.sqrt(x.var(dim='member', ddof=1).mean(dim=['time', 'month']))
                anom = x - x.mean(dim=['time', 'member'])
                ds_out[f"{var}_anom_p95"] = anom.quantile(0.95, dim=['time', 'month', 'member'], skipna=False).drop_vars('quantile')
            continue

        # NOTE: the emulated data has separate 'time' (year) and 'month' dims, while the
        # baseline's single 'time' axis already spans every (year, month) combination -
        # both must be pooled together here so the two are computed over the same set of
        # timesteps (otherwise std/p95 here would only reflect interannual variability at
        # fixed calendar month, excluding the much larger seasonal-cycle signal).
        ds_metrics_new[f"{var}_mean"] = ds_new_raw[var].mean(dim=['time', 'month', 'member']).compute()
        ds_metrics_new[f"{var}_std"]  = ds_new_raw[var].std(dim=['time', 'month']).mean(dim='member').compute()
        ds_metrics_new[f"{var}_p95"]  = ds_new_raw[var].quantile(0.95, dim=['time', 'month', 'member']).compute()

        # Baseline
        ds_metrics_base[f"{var}_mean"] = ds_base_raw[var].mean(dim=['time', 'member']).compute()
        ds_metrics_base[f"{var}_std"]  = ds_base_raw[var].std(dim='time').mean(dim='member').compute()
        ds_metrics_base[f"{var}_p95"]  = ds_base_raw[var].quantile(0.95, dim=['time', 'member']).compute()

    for ds_out in (ds_metrics_new, ds_metrics_base):
        ds_out.attrs['deseasonalize'] = int(deseasonalize)

    ds_metrics_new.to_netcdf(output_path_emulated)
    ds_metrics_base.to_netcdf(output_path_base)

    return

def split_year_month(da: xr.DataArray) -> xr.DataArray:
    """
    Splits a monthly datetime 'time' axis into separate 'time' (year) and
    'month' dimensions, matching the layout of the emulated benchmark data.
    """
    da = da.assign_coords(
        year=('time', da['time'].dt.year.values),
        month=('time', da['time'].dt.month.values),
    )
    da = da.set_index(time=['year', 'month']).unstack('time')
    return da.rename({'year': 'time'})

def benchmark_cell_departures(
    emulator_path: str,
    baseline_path: str,
    var: str,
    lat: float,
    lon: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns the monthly departures of `var` from the monthly climatology of the
    period at the grid cell nearest to (`lat`, `lon`), as (member, year * month)
    arrays for MIT EarthSampler and the IGSM. Each method uses its own
    climatology, so their different baselines cancel.
    """
    x_new = xr.open_dataset(emulator_path)[var]
    if 'forcing' in x_new.dims:
        x_new = x_new.isel(forcing=0, drop=True)
    x_new = x_new.sel(lat=lat, lon=lon % 360, method='nearest').load()
    x_base = xr.open_dataset(f"{baseline_path}_{var}.nc")[var]
    x_base = split_year_month(x_base.sel(lat=lat, lon=lon % 360, method='nearest').load())

    departures = []
    for x in (x_new, x_base):
        dep = (x - x.mean(dim=['time', 'member'])).transpose('member', 'time', 'month')
        departures.append(dep.values.reshape(dep.sizes['member'], -1))
    return departures[0], departures[1]

# ============================================================
# Part B: EPPA ensemble emulation and regional climatological comparisons
# ============================================================

SLCF_SPECIES = ['Sulfur', 'BC', 'OC', 'NH3', 'NOx', 'VOC', 'CO', 'NOx aviation']

# Three-layer energy balance parameters that reproduce each ESM in FaIR
FAIR_CLIMATE_PARAMS: dict[str, dict[str, list[float] | float | bool | int]] = {
    "MPI-ESM1-2-LR": {
        'ocean_heat_capacity': [5.1522213710251, 10.6633777019278, 94.8353723689027],
        'ocean_heat_transfer': [1.40141603300644, 1.94699560635135, 1.07437754098766],
        'deep_ocean_efficacy': 1.26103647164075,
        'gamma_autocorrelation': 2.40273170969142,
        'sigma_eta': 0.466031501856091,
        'sigma_xi': 0.714647137414637,
        'forcing_4co2': 8.93174508612175,
        'stochastic_run': False,
        'use_seed': True,
        'seed': 42
    },
}

def run_fair_co2_equiv(
    df_co2_equiv: pd.DataFrame,
    EPPA_start_year_half: float,
    model: str = 'MPI-ESM1-2-LR',
    non_co2_mode: Literal['zero', 'ssp245_slcf'] = 'zero',
) -> FAIR:
    """
    Runs a FaIR ensemble in which each member's future 'CO2 FFI' emissions are
    replaced by one column of `df_co2_equiv` (a CO2-equivalent EPPA scenario).
    Emissions before `EPPA_start_year_half` follow SSP2-4.5 for all species;
    solar and volcanic forcing follow SSP2-4.5 throughout.

    After `EPPA_start_year_half`, `non_co2_mode` sets the other emitted species:
    - 'zero': all species other than 'CO2 FFI' are set to zero, including
      aerosols and their precursors.
    - 'ssp245_slcf': aerosols and their precursors (`SLCF_SPECIES`) keep their
      SSP2-4.5 emissions. Other species stay at zero, as the CO2-eq total
      already includes the non-CO2 greenhouse gases.
    """

    n_members = df_co2_equiv.shape[1]
    scenario_names = [f"Member_{i}" for i in df_co2_equiv.columns]

    # Time setup
    start_year = 1850
    end_year = df_co2_equiv.index.max()

    # Create FaIR instance just to get historiacl
    f_ref = FAIR()
    f_ref.define_time(start_year, end_year + 1, 1)
    f_ref.define_scenarios(['ssp245'])
    f_ref.define_configs([model])
    species, properties = read_properties()
    f_ref.define_species(species, properties)
    f_ref.allocate()
    f_ref.fill_species_configs()
    f_ref.fill_from_rcmip()

    # Create FaIR ensemble
    f = FAIR()
    f.define_time(start_year, end_year + 1, 1)
    f.define_scenarios(scenario_names)
    f.define_configs([model])
    f.define_species(species, properties)
    f.allocate()
    f.species_configs = f_ref.species_configs
    f.forcing[:] = np.tile(f_ref.forcing.values, (1, n_members, 1, 1))

    # Grab historical data from reference
    EPPA_start_idx = np.where(f.timepoints == EPPA_start_year_half)[0][0]
    hist_data = f_ref.emissions[:EPPA_start_idx, 0, 0, :].values # Shape: [time, specie]

    # Brodcast historical data to ensemble
    history_broadcasted = np.tile(hist_data[:, np.newaxis, np.newaxis, :], (1, n_members, 1, 1))
    f.emissions[:EPPA_start_idx, :, :, :] = history_broadcasted

    # Zero out future emisisons and replace with EPPA
    f.emissions[EPPA_start_idx:, :, :, :] = 0
    co2_ffi_idx = f.species.index('CO2 FFI')
    f.emissions[EPPA_start_idx:, :, 0, co2_ffi_idx] = df_co2_equiv.values

    # Keep SSP2-4.5 aerosol and precursor emissions after the EPPA start year
    if non_co2_mode == 'ssp245_slcf':
        for specie in SLCF_SPECIES:
            specie_idx = f.species.index(specie)
            ssp_future = f_ref.emissions[EPPA_start_idx:, 0, 0, specie_idx].values
            f.emissions[EPPA_start_idx:, :, 0, specie_idx] = ssp_future[:, np.newaxis]
    elif non_co2_mode != 'zero':
        raise ValueError(f"Error: non_co2_mode ({non_co2_mode}) not recognized.")

    if model not in FAIR_CLIMATE_PARAMS:
        raise ValueError(f"Error: model ({model}) not recognized.")

    # Fill climate configurations
    for param, value in FAIR_CLIMATE_PARAMS[model].items():
        fill(f.climate_configs[param], value, config=model)

    initialise(f.concentration, f.species_configs['baseline_concentration'])
    initialise(f.forcing, 0)
    initialise(f.temperature, 0)
    initialise(f.cumulative_emissions, 0)
    initialise(f.airborne_emissions, 0)

    f.run()

    return f

def load_EPPA_emissions(
    file_path: str,
    EPPA_start_year: int,
    is_csv: bool = True,
    sheet_name: str | None = None,
    n_members: int | None = None,
    save_path: str | None = None,
) -> pd.DataFrame:
    """
    Loads EPPA emissions data, selects `n_members` ensemble members, and
    interpolates to annual steps. Returns a DataFrame with years as the index
    and ensemble members as columns.
    """
    # 1. Define the specific years present in the columns
    # [2007, 2010, 2015, ..., 2100]
    if EPPA_start_year == 2007:
        years = [2007] + list(range(2010, 2105, 5))
    elif EPPA_start_year == 2020:
        years = [2020] + list(range(2025, 2105, 5))

    # 2. Load the specific columns (dropping labels and 'sum')
    # We cast years to string to match CSV headers
    if is_csv:
        df = pd.read_csv(file_path, usecols=[str(y) for y in years])
    else:
        df = pd.read_excel(file_path, sheet_name=sheet_name, usecols=[str(y) for y in years])

    mask = df != 'Eps'
    df = df[mask.all(axis=1)]
    df = df.dropna(how='all')

    # 3. Slice the requested number of ensemble members (rows)
    if n_members is not None:
        df = df.iloc[:n_members]

    # 4. Transpose so Years are the Index (required for interpolation)
    df = df.apply(pd.to_numeric, errors='coerce')
    df = df.T
    df.index = df.index.astype(int)

    # 5. Reindex to full annual range (2007-2100) and fill gaps linearly
    df_annual = df.reindex(range(EPPA_start_year, 2101)).interpolate(method='linear')

    if save_path:
        save_path = f'data/EPPA/processed/{save_path}'
        if not is_csv:
            save_path += f'_{sheet_name}'
        with open(save_path + '.pkl', "wb") as f:
            pickle.dump(df_annual, f)

    return df_annual/1000

def EPPA_to_FaIR(
    EPPA_sheets: list[str],
    EPPA_path: str,
    EPPA_start_year: int,
    EPPA_start_year_half: float,
    is_csv: bool,
    save_path: str | None = None,
    non_co2_mode: Literal['zero', 'ssp245_slcf'] = 'zero',
) -> tuple[FAIR, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """
    Runs `load_EPPA_emissions` + `run_fair_co2_equiv` for each EPPA sheet/scenario
    and collects the resulting CO2 FFI emissions and surface temperature ensembles.
    `non_co2_mode` is passed to `run_fair_co2_equiv`.
    """

    f_emis_dict, f_temp_dict = {}, {}
    for sheet_name in EPPA_sheets:
        EPPA_df = load_EPPA_emissions(EPPA_path, EPPA_start_year, is_csv, sheet_name, save_path=save_path)
        f = run_fair_co2_equiv(EPPA_df, EPPA_start_year_half, non_co2_mode=non_co2_mode)
        f_emis_dict[sheet_name] = np.squeeze(f.emissions.loc[dict(specie='CO2 FFI')].values)
        f_temp_dict[sheet_name] = np.squeeze(f.temperature.loc[dict(layer=0)].values)

    return f, f_emis_dict, f_temp_dict

def generate_scenario_ensembles(
    emulator: AbstractEmulator,
    scenario: str,
    gmst: float,
    months: int | list[int],
    output_dir: str,
    output_file: str,
    n_samples: int = 50,
    add_climatology: bool = False,
    seed: int | None = None,
) -> xr.Dataset:
    """
    Generates (or loads, if already on disk) `n_samples` emulator realizations
    for a single scenario/GMST at one month or a list of months (e.g. a season).
    If `seed` is given, month m uses seed + m, so the draws are reproducible;
    otherwise the emulator draws a random seed for each call.
    """

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, output_file)

    if os.path.exists(output_path):
        print(f"[{scenario}] Data already exists for requested months. Loading from {output_path}...")
        return xr.open_dataset(output_path)

    months_list = [months] if isinstance(months, int) else months

    emulator.compile(n_samples=n_samples)
    print(f"[{scenario}] Generating {n_samples} samples (GMST={gmst:.2f}) for months {months_list}...")

    monthly_runs = []
    for m in months_list:
        if seed is None:
            ds_m = emulator(gmst, m, xarray=True)
        else:
            ds_m = emulator(gmst=gmst, month=m, seed=seed + m, xarray=True)
        monthly_runs.append(ds_m)

    if len(monthly_runs) > 1:
        ds = xr.concat(monthly_runs, dim='month')
    else:
        ds = monthly_runs[0]

    if add_climatology:
        print(f"[{scenario}] Adding climatology...")
        clim_ds = emulator.climatology

        if 'month' in clim_ds.coords:
            clim_months = clim_ds.sel(month=months_list)
        else:
            clim_months = clim_ds

        # Add climatology to anomalies
        ds = ds + clim_months

        # Convert temperature from Kelvin to Celsius
        if 'tas' in ds:
            ds['tas'] = ds['tas'] - 273.15
            ds['tas'].attrs['units'] = 'degC'

    ds.to_netcdf(output_path)

    return ds

def compare_warming_levels_regional(
    ds_1: xr.Dataset,
    ds_2: xr.Dataset,
    gmst_1: float,
    gmst_2: float,
    month: int,
    fdr_q: float = 0.05,
    land_only: bool = False,
) -> xr.Dataset:
    """
    Compares two warming levels for all member-resolved variables using a
    Welch's t-test with Benjamini-Hochberg FDR control, aggregated to
    area-weighted means over the IPCC AR6 land regions. If `land_only` is
    True, ocean grid cells inside the AR6 polygons are excluded from the
    regional means.
    """
    # 1. Define the IPCC AR6 Land Regions mask
    print("Applying IPCC AR6 regional mask...")
    ar6_regions = regionmask.defined_regions.ar6.land
    mask = ar6_regions.mask(ds_1.lon, ds_1.lat)
    if land_only:
        mask = mask.where(get_land_mask(ds_1))

    variables = [v for v in ds_1.data_vars if 'member' in ds_1[v].dims]
    print(f"Analyzing variables at regional level: {variables}")

    # 2. Extract valid region indices from the grid (ignoring NaNs/Ocean)
    unique_vals = np.unique(mask)
    valid_regions = unique_vals[~np.isnan(unique_vals)].astype(int)

    # 3. Calculate spatial weights (cosine of latitude)
    weights = np.cos(np.deg2rad(ds_1.lat))

    # Helper function to area-weight and aggregate safely via loops
    def aggregate_regions(ds):
        reg_datasets = []
        for reg_idx in valid_regions:
            # Filter to region, apply weights, and average over space
            ds_reg = ds.where(mask == reg_idx).weighted(weights).mean(dim=['lat', 'lon'])
            # Expand to create a 'region' dimension for downstream concatenation
            ds_reg = ds_reg.expand_dims(region=[reg_idx])
            reg_datasets.append(ds_reg)
        return xr.concat(reg_datasets, dim='region').transpose('member', 'region')

    print("  > Area-weighting and aggregating Scenario 1...")
    ds_1_reg = aggregate_regions(ds_1)

    print("  > Area-weighting and aggregating Scenario 2...")
    ds_2_reg = aggregate_regions(ds_2)

    data_vars_dict = {}

    # 4. Loop through variables and compute statistics
    for var_name in variables:
        print(f"  > Processing stats for {var_name}...")

        vals_1 = ds_1_reg[var_name].values
        vals_2 = ds_2_reg[var_name].values

        # A. Compute Welch's t-test along the 'member' axis (axis=0)
        t_stat, p_values = stats.ttest_ind(vals_2, vals_1, axis=0, equal_var=False)

        # B. Calculate Mean Difference (Signal: ds_2 - ds_1)
        mean_diff = np.mean(vals_2, axis=0) - np.mean(vals_1, axis=0)

        # C. Apply FDR Correction
        fdr_alpha = fdr_threshold(p_values, fdr_q)
        print(f"    FDR Threshold for {var_name}: {fdr_alpha:.6e}")

        # D. Create Significance Mask
        sig_mask = np.where(np.isnan(p_values), False, p_values <= fdr_alpha)

        # E. Store results
        data_vars_dict[f"{var_name}_diff"] = (("region",), mean_diff)
        data_vars_dict[f"{var_name}_p_value"] = (("region",), p_values)
        data_vars_dict[f"{var_name}_significant"] = (("region",), sig_mask.astype(int))
        data_vars_dict[f"{var_name}_fdr_threshold"] = ((), fdr_alpha)

    # 5. Attach human-readable region abbreviations for easier downstream plotting
    region_ids = ds_1_reg.region.values
    region_abbrevs = [ar6_regions[int(r)].abbrev for r in region_ids]
    region_names = [ar6_regions[int(r)].name for r in region_ids]

    ds_stats = xr.Dataset(
        data_vars=data_vars_dict,
        coords={
            "region": region_ids,
            "region_abbrev": ("region", region_abbrevs),
            "region_name": ("region", region_names)
        },
        attrs={
            "description": f"IPCC AR6 Regional comparison: GMST {gmst_1} vs {gmst_2}",
            "month": month,
            "fdr_q": fdr_q,
            "land_only": int(land_only),
        }
    )

    return ds_stats

def compute_and_save_stats(
    ds_1: xr.Dataset,
    ds_2: xr.Dataset,
    gmst_1: float,
    gmst_2: float,
    month: int,
    output_dir: str,
    output_file: str,
    fdr_q: float = 0.05,
    land_only: bool = False,
) -> xr.Dataset:
    """
    Computes regional warming-level comparison statistics via
    `compare_warming_levels_regional`, or loads them from disk if the output
    file already exists. `land_only` is passed to `compare_warming_levels_regional`.
    """
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, output_file)

    # 1. Check if the file already exists
    if os.path.exists(output_path):
        print(f"Stats already exist. Loading from {output_file}...")
        return xr.open_dataset(output_path)

    # 2. If it doesn't exist, run the computation
    print(f"Computing regional statistics for {output_file}...")
    ds_stats = compare_warming_levels_regional(
        ds_1=ds_1,
        ds_2=ds_2,
        gmst_1=gmst_1,
        gmst_2=gmst_2,
        month=month,
        fdr_q=fdr_q,
        land_only=land_only,
    )

    # 3. Save to disk for future runs
    ds_stats.to_netcdf(output_path)

    return ds_stats

def load_seasonal_data(target_scenarios: list[str], prefix: str = "EPPA") -> xr.Dataset:
    """
    Loads the pre-generated JJA/DJF absolute-value datasets for each EPPA
    scenario (from `generate_scenario_ensembles`) and combines them into a
    single dataset with 'scenario' and 'season' dimensions. `prefix` selects
    the scenario folder prefix (default 'EPPA').
    """
    scenario_datasets = []

    for scenario in target_scenarios:
        season_datasets = []
        processed_dir = f"data/emulated/processed/scenario/{prefix}_{scenario}"

        for season in ["JJA", "DJF"]:
            output_path = os.path.join(processed_dir, f"absolute_{season}_2100.nc")
            ds_season = xr.open_dataset(output_path)
            ds_season = ds_season.expand_dims(season=[season])
            season_datasets.append(ds_season)

        ds_combined_seasons = xr.concat(season_datasets, dim="season", join="outer")

        ds_combined_seasons = ds_combined_seasons.expand_dims(scenario=[scenario])
        scenario_datasets.append(ds_combined_seasons)

    ds_seasonal = xr.concat(scenario_datasets, dim="scenario")

    return ds_seasonal

# ============================================================
# Part C: Emulating CMIP7 Wet Bulb Temperature
# ============================================================

CMIP7_GMST_PATH: str = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "data", "FaIR", "outputs", "tas_CMIP7_final_MPI.nc")
CMIP7_IIASA_PREFIX: str = 'Climate Assessment|Harmonized and Infilled|Emissions|'
_CMIP7_IIASA_NAMES: dict[str, str] = {
    'CO2|Energy and Industrial Processes': 'CO2 FFI', 'CO2|AFOLU': 'CO2 AFOLU',
    'HFC43-10': 'HFC-4310mee', 'cC4F8': 'c-C4F8',
}
# Same quantity under two labels
_CMIP7_UNIT_ALIASES: set[tuple[str, str]] = {('kt HFC4310/yr', 'kt HFC4310mee/yr')}

def _iiasa_to_fair_name(variable: str) -> str:
    """Converts an IIASA emissions variable name (e.g. '...|Emissions|CFC11') to its FaIR specie name ('CFC-11')."""
    name = variable.removeprefix(CMIP7_IIASA_PREFIX)
    name = _CMIP7_IIASA_NAMES.get(name, name.removeprefix('HFC|'))
    return _CMIP7_IIASA_NAMES.get(name, re.sub(r'^(CFC|HCFC|HFC|Halon)(\d)', r'\1-\2', name))

def build_cmip7_emissions(
    repo_csv: str,
    iiasa_xlsx: str,
    splice_year: int = 2023,
    blend_years: int = 50,
) -> pd.DataFrame:
    """
    Builds FaIR emissions (1750-2500) for the seven final ScenarioMIP-CMIP7 markers.

    - Before `splice_year`: history from the cmip7-scenariomip repo file `repo_csv`.
    - `splice_year` to 2100: final harmonised and infilled IIASA marker emissions
      (`iiasa_xlsx`, Zenodo 10.5281/zenodo.19825038).
    - After 2100: the indicative repo extensions, shifted by the 2100 difference
      (IIASA - repo). The shift falls linearly to zero over `blend_years`.
      Species other than CO2 are clipped at zero.

    Rows keep the layout of `repo_csv`; scenarios match through the `model` column.
    """
    df_repo = pd.read_csv(repo_csv)
    df_iiasa = pd.read_excel(iiasa_xlsx, sheet_name='data')
    df_iiasa = df_iiasa[df_iiasa['variable'].str.startswith(CMIP7_IIASA_PREFIX)].copy()
    df_iiasa['specie'] = df_iiasa['variable'].map(_iiasa_to_fair_name)
    df_iiasa = df_iiasa.set_index(['model', 'specie'])

    splice_cols = [f"{y}.5" for y in range(splice_year, 2101)]
    blend_cols = [f"{y}.5" for y in range(2101, 2101 + blend_years)]
    weights = 1 - (np.arange(2101, 2101 + blend_years) - 2100) / blend_years

    df_out = df_repo.copy()
    for i, row in df_repo.iterrows():
        final = df_iiasa.loc[(row['model'], row['variable'])]
        if final['unit'] != row['unit'] and (row['unit'], final['unit']) not in _CMIP7_UNIT_ALIASES:
            raise ValueError(f"Unit mismatch for {row['model']} {row['variable']}: {row['unit']} vs {final['unit']}")

        df_out.loc[i, splice_cols] = final[[str(y) for y in range(splice_year, 2101)]].values.astype(float)
        offset = float(final['2100']) - float(row['2100.5'])
        blended = row[blend_cols].values.astype(float) + offset * weights
        if not row['variable'].startswith('CO2'):
            blended = np.clip(blended, 0, None)
        df_out.loc[i, blend_cols] = blended

    return df_out

def run_fair_cmip7(
    emissions: pd.DataFrame,
    forcing_file: str,
    scenarios: list[str],
    model: str = 'MPI-ESM1-2-LR',
    start_year: int = 1850,
    end_year: int = 2500,
) -> FAIR:
    """
    Runs FaIR for ScenarioMIP-CMIP7 emissions with the single-ESM configuration of
    `run_fair_co2_equiv` (default species configs, `FAIR_CLIMATE_PARAMS[model]`,
    temperature zero at `start_year`). Solar and volcanic forcing come from
    `forcing_file`. The CMIP7 data have no separate aviation NOx, so contrails are
    left out.
    """
    if model not in FAIR_CLIMATE_PARAMS:
        raise ValueError(f"Error: model ({model}) not recognized.")

    species, properties = read_properties()
    for specie in ('NOx aviation', 'Contrails'):
        species.remove(specie)
        properties.pop(specie)

    f = FAIR()
    f.define_time(start_year, end_year + 1, 1)
    f.define_scenarios(scenarios)
    f.define_configs([model])
    f.define_species(species, properties)
    f.allocate()
    f.fill_species_configs()
    f.fill_from_pandas(mode='emissions', df=emissions.copy())
    f.fill_from_csv(forcing_file=forcing_file)

    for param, value in FAIR_CLIMATE_PARAMS[model].items():
        fill(f.climate_configs[param], value, config=model)

    initialise(f.concentration, f.species_configs['baseline_concentration'])
    initialise(f.forcing, 0)
    initialise(f.temperature, 0)
    initialise(f.cumulative_emissions, 0)
    initialise(f.airborne_emissions, 0)

    f.run(progress=False)

    return f

def load_cmip7_gmst(
    scenarios: list[str],
    years: np.ndarray | int,
    path: str = CMIP7_GMST_PATH,
) -> dict[str, np.ndarray]:
    """
    Returns the FaIR GMST (°C relative to 1850, MPI-ESM1-2-LR configuration) of each
    final ScenarioMIP-CMIP7 scenario at timebounds `years`, as written by
    1c_run_FaIR_CMIP7.py.
    """
    gmst = xr.load_dataset(path)['gmst']
    return {s: gmst.sel(scenario=s, timebounds=years).values for s in scenarios}

def add_wet_bulb(ds: xr.Dataset) -> xr.Dataset:
    """
    Adds 'wet_bulb' variable to the dataset using Stull (2011).
    https://journals.ametsoc.org/view/journals/apme/50/11/jamc-d-11-0143.1.xml
    Assumes 'tas' is in Celsius and 'hurs' is in Percent (0-100).
    """
    T = ds['tas']
    RH = ds['hurs']

    T_valid = T.where((T >= -20) & (T <= 50))
    RH_valid = RH.where((RH >= 5) & (RH <= 99))

    # Stull (2011)
    term1 = T_valid * np.arctan(0.151977 * (RH_valid + 8.313659)**0.5)
    term2 = np.arctan(T_valid + RH_valid)
    term3 = np.arctan(RH_valid - 1.676331)
    term4 = 0.00391838 * (RH_valid)**1.5 * np.arctan(0.023101 * RH_valid)
    term5 = 4.686035

    wet_bulb = term1 + term2 - term3 + term4 - term5

    ds['wet_bulb'] = wet_bulb
    ds['wet_bulb'].attrs = {
        "units": "degC",
        "long_name": "Wet Bulb Temperature",
        "comment": "Calculated using Stull (2011) approximation"
    }

    return ds

def compute_cumulative_heat_stress(
    emulator: AbstractEmulator,
    scenario_gmst_dict: dict[str, np.ndarray],
    years: np.ndarray,
    output_dir: str,
    output_file: str,
    threshold: float = 31.0,
) -> xr.Dataset:
    """
    Computes the cumulative Wet Bulb Degree-Days (WBDD) above `threshold`
    across all months for each scenario, saving incrementally as xarray
    datasets to allow resuming (checkpoint per scenario, after every year).
    """

    os.makedirs(output_dir, exist_ok=True)

    # 1. Prepare Static Data & Compile Emulator
    grid_template = emulator.climatology['tas'].isel(month=0, drop=True)

    weights = np.cos(np.deg2rad(grid_template.lat))
    weights.name = "weights"

    days_in_month = {1:31, 2:28.25, 3:31, 4:30, 5:31, 6:30,
                     7:31, 8:31, 9:30, 10:31, 11:30, 12:31}

    print(f"Starting Global Cumulative Analysis (Threshold > {threshold}°C)...")

    scenario_datasets = []

    # 2. Loop Over Scenarios
    for name, gmst_series in scenario_gmst_dict.items():
        print(f"\nProcessing Scenario: {name}")

        # 3. Create a scenario-specific checkpoint file path
        scenario_output_path = os.path.join(output_dir, f"{name}_{output_file}")

        processed_years = []
        if os.path.exists(scenario_output_path):
            with xr.open_dataset(scenario_output_path) as ds_exist:
                history_ds = ds_exist.load()

            processed_years = history_ds.year.values.tolist()

            print(f"  Found existing data for {name}. Resuming from year {processed_years[-1]}...")
            cumulative_grid = history_ds['cumulative_wbdd'].sel(year=processed_years[-1])

        else:
            history_ds = None
            cumulative_grid = xr.zeros_like(grid_template)
            print(f"  No existing data found for {name}. Starting fresh...")

        # Calculate steps for the progress bar
        n_years = len(years)
        n_months = 12
        done_months = len(processed_years) * n_months

        # 4. Loop over years
        with tqdm(total=n_years * n_months, initial=done_months) as pbar:
            for i, year in enumerate(years):
                # Skip if this year was loaded from the checkpoint
                if year in processed_years:
                    continue

                current_gmst = gmst_series[i]
                year_stress_accum = xr.zeros_like(grid_template)

                # 5. Loop over months
                for m in range(1, 13):
                    pbar.set_description(f"{name} | {m:02d}/{year} | ΔΤ={current_gmst:.2f}")
                    clim_m = emulator.climatology.sel(month=m)
                    ds_anom = emulator(current_gmst, m, xarray=True)

                    ds_inputs = xr.Dataset()
                    ds_inputs['tas'] = (ds_anom['tas'] + clim_m['tas']) - 273.15
                    ds_inputs['hurs'] = (ds_anom['hurs'] + clim_m['hurs']).clip(0, 100)

                    ds_inputs = add_wet_bulb(ds_inputs)

                    excess = (ds_inputs['wet_bulb'] - threshold).clip(min=0).fillna(0)
                    monthly_wbdd = excess * days_in_month[m]

                    mean_monthly_stress = monthly_wbdd.mean(dim='member')
                    year_stress_accum = year_stress_accum + mean_monthly_stress
                    pbar.update(1)

                # 6. Accumulate data
                cumulative_grid = cumulative_grid + year_stress_accum
                glob_avg = cumulative_grid.weighted(weights).mean(dim=['lat', 'lon']).item()

                ds_year = xr.Dataset(
                    data_vars={
                        'annual_wbdd': (['year', 'lat', 'lon'], [year_stress_accum.values]),
                        'cumulative_wbdd': (['year', 'lat', 'lon'], [cumulative_grid.values]),
                        'global_avg_cumulative': (['year'], [glob_avg])
                    },
                    coords={
                        'year': [year],
                        'lat': grid_template.lat,
                        'lon': grid_template.lon
                    }
                )

                # 7. Append history and save
                if history_ds is None:
                    history_ds = ds_year
                else:
                    history_ds = xr.concat([history_ds, ds_year], dim='year')

                history_ds.to_netcdf(scenario_output_path)

        history_ds = history_ds.expand_dims(scenario=[name])
        scenario_datasets.append(history_ds)

    # Combine all scenarios into one master dataset and save the final combined file
    ds_master = xr.concat(scenario_datasets, dim='scenario')
    ds_master.to_netcdf(os.path.join(output_dir, output_file))

    return ds_master

def generate_seasonal_data(
    emulator: AbstractEmulator,
    scenario_gmst_dict: dict[str, float],
    output_dir: str,
    output_file: str,
    n_samples: int = 50,
    target_months: list[int] | None = None,
    seed: int | None = None,
) -> xr.Dataset:
    """
    Generates wet-bulb temperature samples for each scenario's target GMST,
    saving incrementally as xarray datasets to allow resuming (checkpoint per scenario,
    combined into one master dataset at the end). `target_months` defaults to
    JJA + DJF. If `seed` is given, scenario i and month m use seed + 100 * i + m.
    """

    os.makedirs(output_dir, exist_ok=True)

    if target_months is None:
        target_months = [6, 7, 8, 12, 1, 2]

    emulator.compile(n_samples=n_samples)

    print(f"Starting Seasonal Wet Bulb Generation ({n_samples} samples/month)...")

    scenario_datasets = []

    # 1. Loop over scenarios
    for i_scn, (name, gmst) in enumerate(scenario_gmst_dict.items()):
        print(f"\nProcessing Scenario: {name} (GMST={gmst:.2f}°C)")

        # 2. Create a scenario-specific checkpoint file path
        scenario_output_path = os.path.join(output_dir, f"{name}_{output_file}")

        processed_months = []
        if os.path.exists(scenario_output_path):
            with xr.open_dataset(scenario_output_path) as ds_exist:
                history_ds = ds_exist.load()

            processed_months = history_ds.month.values.tolist()
            print(f"  Found existing data for {name}. Resuming ({len(processed_months)}/{len(target_months)} months done)...")
        else:
            history_ds = None
            print(f"  No existing data found for {name}. Starting fresh...")

        # 3. Loop over months
        with tqdm(total=len(target_months), initial=len(processed_months)) as pbar:
            for month in target_months:
                # Skip if this month was loaded from the checkpoint
                if month in processed_months:
                    continue

                pbar.set_description(f"{name} | month {month:02d} | ΔΤ={gmst:.2f}")

                clim_m = emulator.climatology.sel(month=month)
                if seed is None:
                    ds_anom = emulator(gmst, month, xarray=True)
                else:
                    ds_anom = emulator(gmst=gmst, month=month, seed=seed + 100 * i_scn + month, xarray=True)

                ds_month = xr.Dataset()
                ds_month['tas'] = (ds_anom['tas'] + clim_m['tas']) - 273.15
                ds_month['hurs'] = ds_anom['hurs'] + clim_m['hurs']

                ds_month = add_wet_bulb(ds_month)
                ds_month = ds_month.expand_dims(month=[month])

                # 4. Append month and save checkpoint
                if history_ds is None:
                    history_ds = ds_month
                else:
                    history_ds = xr.concat([history_ds, ds_month], dim='month')

                history_ds.to_netcdf(scenario_output_path)
                pbar.update(1)

        history_ds = history_ds.sortby('month').expand_dims(scenario=[name])
        scenario_datasets.append(history_ds)

    # 5. Combine all scenarios into one master dataset and save the final combined file
    ds_master = xr.concat(scenario_datasets, dim='scenario')
    ds_master.to_netcdf(os.path.join(output_dir, output_file))

    return ds_master

# ============================================================
# Part D: Emulating CMIP7 Fire Weather / Vapor Pressure Deficit
# ============================================================

def add_vpd(ds: xr.Dataset) -> xr.Dataset:
    """
    Adds 'vpd' (Vapor Pressure Deficit, kPa) to the dataset using the Tetens
    formula. Assumes 'tas' is in Celsius and 'hurs' is in Percent (0-100).
    """
    T = ds['tas']       # Celsius
    RH = ds['hurs']     # Percent (0-100)

    # Saturation Vapor Pressure (Tetens formula)
    es = 0.6112 * np.exp((17.67 * T) / (T + 243.5))

    # Actual Vapor Pressure
    ea = es * (RH / 100.0)

    ds['vpd'] = (es - ea)
    return ds

def get_seasonal_metrics(
    emulator: AbstractEmulator,
    gmst: float,
    season_months: list[int],
) -> xr.DataArray:
    """
    Calculates the seasonal-mean VPD grid for a given GMST, averaged across
    the ensemble members and the months in `season_months`.
    """
    seasonal_accum = []

    # Loop through each month
    for m in season_months:
        # 1. Generate Raw Climate Data
        ds_raw = emulator(gmst, m, xarray=True)

        # 2. Add Climatology (Absolute values needed)
        if 'month' in emulator.climatology.coords:
            clim_ds = emulator.climatology.sel(month=m)
        else:
            clim_ds = emulator.climatology

        ds_inputs = xr.Dataset()
        ds_inputs['tas'] = (ds_raw['tas'] + clim_ds['tas']) - 273.15 # K to C
        ds_inputs['hurs'] = (ds_raw['hurs'] + clim_ds['hurs']).clip(0, 100) # %

        # 3. Calculate VPD
        ds_vpd = add_vpd(ds_inputs.copy())
        seasonal_accum.append(ds_vpd['vpd'].mean(dim='member'))

    # Average the monthly maps to get the Seasonal Average
    return xr.concat(seasonal_accum, dim='month').mean(dim='month')

def generate_fire_weather_grid(
    emulator: AbstractEmulator,
    scenario_gmst_dict: dict[str, list[float]],
    years: list[int],
    output_dir: str,
    output_file: str,
    seasons: dict[str, list[int]] | None = None,
) -> xr.Dataset:
    """
    Computes seasonal-mean VPD grids (CONUS) for each (year, season, scenario)
    combination, saving incrementally as xarray datasets to allow resuming (checkpoint
    after every year).
    """

    if seasons is None:
        seasons = {'JJA': [6, 7, 8], 'SON': [9, 10, 11]}

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, output_file)

    scenario_names = list(scenario_gmst_dict.keys())

    processed_years = []
    if os.path.exists(output_path):
        with xr.open_dataset(output_path) as ds_exist:
            history_ds = ds_exist.load()

        processed_years = history_ds.year.values.tolist()
        print(f"Found existing data. Resuming ({len(processed_years)}/{len(years)} years done)...")
    else:
        history_ds = None
        print("No existing data found. Starting fresh...")

    print("Starting VPD Calculation...")

    with tqdm(total=len(years), initial=len(processed_years)) as pbar:
        for i, year in enumerate(years):
            # Skip if this year was loaded from the checkpoint
            if year in processed_years:
                continue

            pbar.set_description(f"Year {year}")
            print(f"Processing Year {year}...")

            season_datasets = []
            for sea_name, months in seasons.items():
                scen_datasets = []
                for scen in scenario_names:
                    gmst = scenario_gmst_dict[scen][i]
                    vpd_da = get_seasonal_metrics(emulator, gmst, months)

                    ds_combo = xr.Dataset({'vpd': vpd_da})
                    ds_combo = ds_combo.expand_dims(scenario=[scen])
                    scen_datasets.append(ds_combo)

                ds_season = xr.concat(scen_datasets, dim='scenario')
                ds_season = ds_season.expand_dims(season=[sea_name])
                season_datasets.append(ds_season)

            ds_year = xr.concat(season_datasets, dim='season')
            ds_year = ds_year.expand_dims(year=[year])

            # Append year and save checkpoint
            if history_ds is None:
                history_ds = ds_year
            else:
                history_ds = xr.concat([history_ds, ds_year], dim='year')

            history_ds.to_netcdf(output_path)
            pbar.update(1)

    return history_ds

def generate_regional_vpd_timeseries(
    emulator: AbstractEmulator,
    gmst_series: np.ndarray,
    years: np.ndarray,
    output_dir: str,
    output_file: str,
) -> xr.Dataset:
    """
    Calculates a JJA regional VPD time series (realization mean/std + pattern mean)
    across WNA, CNA, ENA, and NCA AR6 regions, saving incrementally as xarray datasets
    to allow resuming (checkpoint after every year).
    """

    regions = ['WNA', 'CNA', 'ENA', 'NCA']
    season_months = [6, 7, 8] # JJA

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, output_file)

    clim_ds = emulator.climatology

    # 1. Pre-calculate the AR6 mask once to save compute time
    ar6_land = regionmask.defined_regions.ar6.land
    mask_2d = ar6_land.mask(clim_ds)
    weights = np.cos(np.deg2rad(clim_ds.lat))

    processed_years = []
    if os.path.exists(output_path):
        with xr.open_dataset(output_path) as ds_exist:
            history_ds = ds_exist.load()

        processed_years = history_ds.year.values.tolist()
        print(f"Found existing data. Resuming from year {processed_years[-1]}...")
    else:
        history_ds = None
        print("No existing data found. Starting fresh...")

    print(f"Calculating Regional Trends (VPD only) for AR6 Regions ({years[0]}-{years[-1]})...")

    # 2. Loop over years
    with tqdm(total=len(years), initial=len(processed_years)) as pbar:
        for i, year in enumerate(years):
            # Skip if this year was loaded from the checkpoint
            if year in processed_years:
                continue

            gmst = gmst_series[i]
            pbar.set_description(f"year {year} | ΔΤ={gmst:.2f}")

            # Temp storage for monthly values
            monthly_accum = {reg: {'r': [], 'p': []} for reg in regions}

            # 3. Loop over months
            for m in season_months:
                ds_raw = emulator(gmst, m, xarray=True)
                clim_m = clim_ds.sel(month=m) if 'month' in clim_ds.coords else clim_ds

                ds_inputs = xr.Dataset()
                ds_inputs['tas'] = (ds_raw['tas'] + clim_m['tas']) - 273.15
                ds_inputs['hurs'] = (ds_raw['hurs'] + clim_m['hurs'])
                ds_inputs['sfcWind'] = (ds_raw['sfcWind'] + clim_m['sfcWind'])

                # Realization method (per member)
                ds_r_vpd = add_vpd(ds_inputs.copy())
                # Pattern method (ensemble mean first)
                ds_p_vpd = add_vpd(ds_inputs.mean(dim='member').copy())

                # 4. Extract regional stats using the AR6 mask
                for reg in regions:
                    reg_idx = ar6_land.map_keys(reg)

                    chunk_r = ds_r_vpd['vpd'].where(mask_2d == reg_idx)
                    chunk_p = ds_p_vpd['vpd'].where(mask_2d == reg_idx)

                    r_val = chunk_r.weighted(weights).mean(dim=['lat', 'lon'])
                    p_val = chunk_p.weighted(weights).mean(dim=['lat', 'lon']).item()

                    monthly_accum[reg]['r'].append(r_val)
                    monthly_accum[reg]['p'].append(p_val)

            # 5. Aggregate season: concat months -> mean over months -> mean/std over members
            reg_means, reg_stds, reg_patterns = [], [], []
            for reg in regions:
                all_months_r = xr.concat(monthly_accum[reg]['r'], dim='month')
                seasonal_avg_r = all_months_r.mean(dim='month')

                reg_means.append(seasonal_avg_r.mean().item())
                reg_stds.append(seasonal_avg_r.std().item())
                reg_patterns.append(np.mean(monthly_accum[reg]['p']))

            ds_year = xr.Dataset(
                data_vars={
                    'vpd_realization_mean': (['year', 'region'], [reg_means]),
                    'vpd_realization_std': (['year', 'region'], [reg_stds]),
                    'vpd_pattern_mean': (['year', 'region'], [reg_patterns]),
                },
                coords={'year': [year], 'region': regions}
            )

            # 6. Append history and save
            if history_ds is None:
                history_ds = ds_year
            else:
                history_ds = xr.concat([history_ds, ds_year], dim='year')

            history_ds.to_netcdf(output_path)
            pbar.update(1)

    return history_ds

# ============================================================
# General helper functions
# ============================================================

def fdr_threshold(p_values: np.ndarray, q: float = 0.05) -> float:
    """
    Benjamini-Hochberg procedure to control the False Discovery Rate.
    Returns the p-value threshold (alpha).
    """
    p_flat = p_values.flatten()
    p_flat = p_flat[~np.isnan(p_flat)] # Ignore NaNs (e.g., oceans if using a land mask)
    p_sorted = np.sort(p_flat)

    m = len(p_sorted)
    if m == 0: return 0.0

    thresholds = (np.arange(1, m + 1) / m) * q
    below_threshold = p_sorted <= thresholds

    if not np.any(below_threshold):
        return 0.0
    return p_sorted[below_threshold][-1]

def open_appendable_nc(
    path: str,
    sample: xr.Dataset,
    variables: list[str],
) -> netCDF4.Dataset:
    """Open or create a netCDF4 file for incremental trajectory appending.
    If `path` exists, reopens in append mode.  Otherwise creates the file with
    an unlimited ``forcing`` dimension and fixed (year, member, lat, lon) dims
    whose sizes and coordinates come from `sample` (an xarray Dataset for one
    trajectory).  Data variables are chunked so each forcing slice is contiguous.
    """

    if os.path.exists(path):
        return netCDF4.Dataset(path, "a")

    nc = netCDF4.Dataset(path, "w")
    nc.createDimension("forcing", None)  # unlimited
    nc.createVariable("forcing", "i4", ("forcing",))

    sample_dims = tuple(sample.dims)
    for d in sample_dims:
        nc.createDimension(d, sample.sizes[d])

    dtype_map = {"year": "i4", "month": "i4", "member": "i4", "lat": "f4", "lon": "f4"}
    for d in sample_dims:
        dtype = dtype_map.get(d, "f4")
        nc.createVariable(d, dtype, (d,))[:] = sample[d].values

    chunksizes = (1,) + tuple(sample.sizes[d] for d in sample_dims)
    var_dims = ("forcing",) + sample_dims

    for v in variables:
        nc.createVariable(v, "f4", var_dims, chunksizes=chunksizes)

    return nc

def advance_rng(n_draws: int) -> None:
    """Burn `n_draws` from the current np.random state to stay in sync.
    Used when resuming: replays the draws that already-written trajectories
    would have consumed, so subsequent draws match an uninterrupted run.
    """

    for _ in range(n_draws):
        np.random.randint(1e9)

def load_picontrol_climatology(
    esm: str,
    variables: list[str],
    annual_mean: bool = False,
) -> xr.Dataset:
    """Build emulator and return the piControl climatology.

    Coordinates are cast to float32 for consistent dtype across all scenarios.
    """
    print("Building emulator and loading piControl climatology...")
    emulator = earthsampler.build_emulator(esm, variables=variables)

    if annual_mean:
        piControl_climatology = emulator._load_climatology().mean("month")
    else:
        piControl_climatology = emulator._load_climatology()

    piControl_climatology = piControl_climatology.assign_coords(
        lat=piControl_climatology.lat.astype("float32"),
        lon=piControl_climatology.lon.astype("float32"),
    )
    print(f"  piControl climatology dims: {dict(piControl_climatology.sizes)}")
    return piControl_climatology

def get_land_mask(ds: xr.Dataset) -> xr.DataArray:
    """
    Creates a boolean land mask (True=Land, False=Ocean)
    matching the grid of the input dataset.
    """
    mask = regionmask.defined_regions.natural_earth_v5_0_0.land_110.mask(ds.lon, ds.lat)
    land_bool = ~np.isnan(mask)

    return land_bool
