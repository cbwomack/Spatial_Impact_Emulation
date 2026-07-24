import pandas as pd
from fair import FAIR
from fair.io import read_properties
from fair.interface import fill, initialise
import numpy as np
import pickle

import os
import netCDF4

import xarray as xr
import matplotlib.pyplot as plt
from scipy import stats
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.util import add_cyclic_point
import matplotlib.gridspec as gridspec
import regionmask

from tqdm import tqdm

import climemu

def run_fair_co2_equiv(df_co2_equiv, EPPA_start_year_half, model='MPI-ESM1-2-LR'):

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

    # MPI parameters
    if model == "MPI-ESM1-2-LR":
        params = {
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
        }
    else:
        raise ValueError(f"Error: model ({model}) not recognized.")

    # Fill climate configurations
    for param, value in params.items():
        fill(f.climate_configs[param], value, config=model)

    initialise(f.concentration, f.species_configs['baseline_concentration'])
    initialise(f.forcing, 0)
    initialise(f.temperature, 0)
    initialise(f.cumulative_emissions, 0)
    initialise(f.airborne_emissions, 0)

    f.run()
    
    return f

def load_EPPA_emissions(file_path, EPPA_start_year, is_csv=True, sheet_name=None, n_members=None, save_path=None):
    """
    Loads emissions data, selects n_members, and interpolates to annual steps.
    Returns a DataFrame with Years as the index and Ensemble Members as columns.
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

def EPPA_to_FaIR(EPPA_sheets, EPPA_path, EPPA_start_year, EPPA_start_year_half, is_csv, save_path=None):

    f_emis_dict, f_temp_dict = {}, {}
    for sheet_name in EPPA_sheets:
        EPPA_df = load_EPPA_emissions(EPPA_path, EPPA_start_year, is_csv, sheet_name, save_path=save_path)
        f = run_fair_co2_equiv(EPPA_df, EPPA_start_year_half)
        f_emis_dict[sheet_name] = np.squeeze(f.emissions.loc[dict(specie='CO2 FFI')].values)
        f_temp_dict[sheet_name] = np.squeeze(f.temperature.loc[dict(layer=0)].values)

    return f, f_emis_dict, f_temp_dict

def add_wet_bulb(ds):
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

def add_fosberg_index(ds):
    """
    Adds 'ffwi' (Fosberg Fire Weather Index) to the dataset.
    
    Variables required in ds:
      - 'tas': Temperature in Celsius
      - 'hurs': Relative Humidity in Percent (0-100)
      - 'sfcWind': Surface Wind Speed in m/s (will be converted to mph/kmh as needed)
      
    Formula Reference:
      Fosberg, M. A. (1978). Weather based indices of fire occurrence. 
      USDA Forest Service Research Paper PSW-134.
    """
    
    # 1. Extract Variables
    T = ds['tas']       # deg C
    RH = ds['hurs']     # %
    U_ms = ds['sfcWind'] # m/s
    
    # 2. Convert Units
    # FFWI uses Fahrenheit and MPH empirically
    T_F = (T * 9/5) + 32
    U_mph = U_ms * 2.23694
    
    # 3. Calculate Equilibrium Moisture Content (EMC)
    # The FFWI relies on the moisture content of fine fuels.
    # Note: These piece-wise functions are standard for FFWI.
    
    # We use xarray's `where` for conditional logic to handle the array operations
    
    # Condition 1: RH < 10%
    emc_low = 0.03229 + 0.281073 * RH - 0.000578 * RH * T_F
    
    # Condition 2: 10% <= RH <= 50%
    emc_mid = 2.22749 + 0.160107 * RH - 0.01478 * T_F
    
    # Condition 3: RH > 50%
    emc_high = 21.0606 + 0.005565 * RH**2 - 0.00035 * RH * T_F - 0.483199 * RH
    
    # Combine into single EMC array
    EMC = xr.where(RH < 10, emc_low, 
                   xr.where(RH <= 50, emc_mid, emc_high))
    
    # 4. Calculate Fuel Moisture Correction (n)
    # This represents the "drying rate"
    eta = 1 - 2 * (EMC / 30.0) + 1.5 * (EMC / 30.0) ** 2 - 0.5 * (EMC / 30.0) ** 3
    
    # 5. Calculate the Index (FFWI)
    # FFWI = n * sqrt(1 + U^2) / 0.3002
    # This non-linear term sqrt(1 + U^2) is why mean-winds fail to capture risk!
    
    ffwi = eta * np.sqrt(1 + U_mph ** 2) / 0.3002
    
    # 6. Clip negative values (physically impossible)
    ffwi = ffwi.where(ffwi > 0, 0)

    # 7. Add to Dataset
    ds['ffwi'] = ffwi
    ds['ffwi'].attrs = {
        "units": "1", # Dimensionless index
        "long_name": "Fosberg Fire Weather Index",
        "description": "Metric of fire weather potential based on temp, humidity, and wind.",
        "thresholds": "Low: <20, Moderate: 20-30, High: 30-50, Very High: >50"
    }
    
    return ds

def fdr_threshold(p_values, q=0.05):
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

def compare_warming_levels(emulator, gmst_1, gmst_2, month, n_samples=50, fdr_q=0.05):
    """
    Compare two warming levels for ALL variables (tas, pr, hurs, sfcWind) using the emulator.
    
    Parameters:
    -----------
    emulator : object
        The instantiated climemu emulator.
    gmst_1, gmst_2 : float
        The global mean surface temperature anomalies to compare (e.g., 0.85 vs 2.0).
    month : int
        The month index (1=Jan, 7=Jul).
    n_samples : int
        Number of realizations (members) to generate.
    fdr_q : float
        The False Discovery Rate threshold (alpha).
        
    Returns:
    --------
    ds_stats : xr.Dataset
        A dataset containing the statistical results (diff, p_value, significance mask)
        for all variables.
    """
    
    # 1. Compile/Prepare Emulator (if dynamic recompilation is needed)
    # emulator.compile(n_samples=n_samples) 

    # 2. Generate Realizations ONCE (Returns xr.Dataset with dims: member, lat, lon)
    #    This is the most computationally expensive part, so we do it only once.
    print(f"Generating {n_samples} samples for GMST={gmst_1}...")
    ds_1 = emulator(gmst_1, month, xarray=True)
    
    print(f"Generating {n_samples} samples for GMST={gmst_2}...")
    ds_2 = emulator(gmst_2, month, xarray=True)

    # 3. Define variables to loop over
    #    Auto-detect variables in the dataset that have 'member' dimension, 
    #    or define a fixed list like ['tas', 'pr', 'hurs', 'sfcWind']
    variables = [v for v in ds_1.data_vars if 'member' in ds_1[v].dims]
    
    print(f"Analyzing variables: {variables}")

    # Dictionary to hold data variables for the final dataset
    data_vars_dict = {}

    # 4. Loop through each variable and compute statistics
    for var_name in variables:
        print(f"  > Processing {var_name}...")
        
        vals_1 = ds_1[var_name].values
        vals_2 = ds_2[var_name].values

        # A. Compute Welch's t-test (Independent samples, unequal variance)
        #    axis=0 corresponds to the 'member' dimension
        t_stat, p_values = stats.ttest_ind(vals_2, vals_1, axis=0, equal_var=False)
        
        # B. Calculate Mean Difference (Signal: gm_2 - gm_1)
        mean_diff = np.mean(vals_2, axis=0) - np.mean(vals_1, axis=0)

        # C. Apply FDR Correction
        fdr_alpha = fdr_threshold(p_values, fdr_q)
        print(f"    FDR Threshold (alpha) for {var_name}: {fdr_alpha:.6e}")

        # D. Create Significance Mask
        sig_mask = np.where(np.isnan(p_values), False, p_values <= fdr_alpha)

        # E. Store results in the dictionary
        data_vars_dict[f"{var_name}_diff"] = (("lat", "lon"), mean_diff)
        data_vars_dict[f"{var_name}_p_value"] = (("lat", "lon"), p_values)
        data_vars_dict[f"{var_name}_significant"] = (("lat", "lon"), sig_mask.astype(int))
        data_vars_dict[f"{var_name}_fdr_threshold"] = ((), fdr_alpha)

    # 5. Package Output
    #    We keep the lat/lon coordinates from the generated dataset
    coords = {k: v for k, v in ds_1.coords.items() if k != 'member'}
    
    ds_stats = xr.Dataset(
        data_vars=data_vars_dict,
        coords=coords,
        attrs={
            "description": f"Comparison of all variables at GMST {gmst_1} vs {gmst_2}",
            "month": month,
            "n_samples": n_samples,
            "fdr_q": fdr_q
        }
    )

    return ds_stats

## PLots

def plot_significance_map(ds, variable, ax=None, title=None, units=None, cmap=None):
    """
    Plot a single variable's difference with significance hatching.
    Now supports passing an 'ax' argument for subplotting.
    """
    
    # --- Smart Variable Detection ---
    # If user passes 'tas', but dataset only has 'tas_diff', find it.
    if variable not in ds:
        if f"{variable}_diff" in ds:
            plot_var = f"{variable}_diff"
            sig_var = f"{variable}_significant"
        else:
            raise KeyError(f"Variable '{variable}' or '{variable}_diff' not found in dataset.")
    else:
        plot_var = variable
        # Try to deduce significance variable name
        base_name = variable.replace('_diff', '')
        sig_var = f"{base_name}_significant"
    
    # Default Colormaps based on variable type
    if cmap is None:
        if 'tas' in plot_var: cmap = 'RdBu_r'   # Red=Hot
        elif 'pr' in plot_var: cmap = 'BrBG'    # Brown=Dry, Green=Wet
        elif 'hurs' in plot_var: cmap = 'BrBG'
        else: cmap = 'viridis'

    # --- Extract Data ---
    data = ds[plot_var]
    mask = ds[sig_var].values
    lat = ds['lat']
    lon = ds['lon']

    data_cyc, lon_cyc = add_cyclic_point(data, coord=lon)
    mask_cyc, _ = add_cyclic_point(mask, coord=lon)

    # --- Setup Plot ---
    # If no axis is provided, create a new figure
    if ax is None:
        fig = plt.figure(figsize=(10, 5))
        ax = plt.axes(projection=ccrs.Robinson())
    
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
    #ax.add_feature(cfeature.BORDERS, linestyle=':', alpha=0.5)

    # --- Plot Data ---
    # Smart colorbar scaling (centered for diffs)
    vmax = np.max(np.abs(data.values))
    # Avoid zero-division if diff is exactly 0 everywhere
    if vmax == 0: vmax = 0.1 
    
    im = ax.pcolormesh(lon_cyc, lat, data_cyc, transform=ccrs.PlateCarree(),
                       cmap=cmap, vmin=-vmax, vmax=vmax, shading='auto')

    # --- Overlay Significance ---
    # Hatching: '...' is dots. Levels [0.5, 1.5] ensures we only hatch 1s.
    ax.contourf(lon_cyc, lat, mask_cyc, levels=[0.5, 1.5], transform=ccrs.PlateCarree(),
                colors='none', hatches=['...'])

    # --- Aesthetics ---
    ax.set_title(title if title else f"{plot_var} (Stippled = Sig.)", fontsize=10)
    
    # Return mappable so we can make colorbars later if doing subplots
    return im

def plot_4x4_panel(ds_jan_A, ds_jan_B, ds_jul_A, ds_jul_B):
    """
    Plots a 4-variable x 4-column grid.
    Columns: [Jan Comp A] [Jan Comp B]  |spacer|  [Jul Comp A] [Jul Comp B]
    """
    
    # --- Configuration ---
    variables = [
        ('tas', 'Temperature', 'RdBu_r'),
        ('pr', 'Precipitation', 'BrBG'),
        ('hurs', 'Rel. Humidity', 'BrBG'),
        ('sfcWind', 'Surface Wind', 'RdBu_r')
    ]
    
    # Comparison Labels (for top headers)
    col_labels = [
        "Jan: Ref vs 1.5°C", 
        "Jan: 1.5°C vs 2.0°C", 
        "", # Spacer
        "Jul: Ref vs 1.5°C", 
        "Jul: 1.5°C vs 2.0°C"
    ]

    # --- Setup Figure & Grid ---
    fig = plt.figure(figsize=(20, 16)) # Large figure for 4x4
    
    # GridSpec: 4 Rows, 5 Columns (Middle col is spacer)
    # width_ratios=[1, 1, 0.1, 1, 1] makes the middle col 10% the width of others
    gs = gridspec.GridSpec(4, 5, figure=fig, 
                           width_ratios=[1, 1, 0.1, 1, 1],
                           wspace=0.05, # Tight space between paired cols
                           hspace=0.2)  # Space between variable rows

    # --- Main Loop ---
    for row_idx, (var_code, var_name, cmap) in enumerate(variables):
        
        # We process the 4 data columns mapping to indices 0, 1, 3, 4 (skipping 2)
        datasets = [ds_jan_A, ds_jan_B, ds_jul_A, ds_jul_B]
        grid_cols = [0, 1, 3, 4] 
        
        for i, (ds, col_idx) in enumerate(zip(datasets, grid_cols)):
            
            # Create Axis
            ax = fig.add_subplot(gs[row_idx, col_idx], projection=ccrs.Robinson())
            
            # Use your existing single-plot function
            # Note: We pass title=None to avoid clutter; we'll add headers manually
            im = plot_significance_map(
                ds, 
                variable=var_code, 
                ax=ax, 
                cmap=cmap,
                title=None 
            )
            
            # --- Column Headers (Only on Row 0) ---
            if row_idx == 0:
                ax.set_title(col_labels[col_idx], fontsize=14, pad=15, fontweight='bold')

            # --- Row Labels (Only on Col 0) ---
            if col_idx == 0:
                # Place text to the left of the axis
                ax.text(-0.07, 0.55, var_name, va='center', ha='right', 
                        rotation='vertical', transform=ax.transAxes, 
                        fontsize=16, fontweight='bold')

            # --- Colorbars ---
            # Add a small colorbar to each plot to handle different scales
            cbar = plt.colorbar(im, ax=ax, orientation='horizontal', 
                                pad=0.05, shrink=0.9, aspect=40)
            
            # Optimize colorbar ticks (max 3 ticks to avoid crowding)
            # This keeps the plot clean
            from matplotlib.ticker import MaxNLocator
            cbar.locator = MaxNLocator(nbins=3) 
            cbar.update_ticks()

    #plt.suptitle("Climate Impact Emergence: January vs. July", fontsize=20, y=0.96)
    
    return fig

# ============================================================
# MIT Earth Sampler helper functions
# ============================================================

def open_appendable_nc(path, sample, variables):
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

def advance_rng(n_draws):
    """Burn `n_draws` from the current np.random state to stay in sync.
    Used when resuming: replays the draws that already-written trajectories
    would have consumed, so subsequent draws match an uninterrupted run.
    """

    for _ in range(n_draws):
        np.random.randint(1e9)

def load_picontrol_climatology(esm, variables, annual_mean=False):
    """Build emulator and return the piControl climatology.

    Coordinates are cast to float32 for consistent dtype across all scenarios.
    """
    print("Building emulator and loading piControl climatology...")
    emulator = climemu.build_emulator(name=esm, variables=variables)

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

def get_global_annual_anomaly(ds, variable, emulator):
    """
    Calculates the global, annual, ensemble mean ANOMALY relative 
    to the emulator's climatology.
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
    emulator,
    gmst_dict: dict,
    esm_name: str,
    scenario: str,
    output_dir: str,
    output_file: str,
    target_years: list,
    target_forcing: list,
    target_months: list,
    variables: list = ["tas", "pr", "hurs", "sfcWind"],
    seed: int = 42,
    add_climatology: bool = False
) -> None:
    """
    Generates emulated climate trajectories and appends them to a netCDF file.
    No data is returned; all output is saved directly to disk.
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
                        clim = emulator.climatology(month=m)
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

def generate_scenario_ensembles(emulator, scenario, gmst, months, output_dir, output_file, n_samples=50, add_climatology=False):
    """
    Generates emulator samples for a dictionary of target GMSTs.
    
    Parameters:
    -----------
    emulator : object
        Instantiated climemu emulator.
    scenario : str
        Scenario name
    months : int or list of ints
        Target month (e.g., 1) or list of months for a season (e.g., [12, 1, 2])
    n_samples : int
        Number of ensemble members.
    add_climatology : bool
        If True, adds the emulator's base climatology to the generated anomalies.
        
    Returns:
    --------
    dict of xr.Dataset
        Dictionary containing the generated xarray dataset for each scenario.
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
        ds_m = emulator(gmst, m, xarray=True)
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

def compute_and_save_stats(ds_1, ds_2, gmst_1, gmst_2, month, output_dir, output_file, fdr_q=0.05):
    """
    Computes regional statistics or loads them if they already exist on disk.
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
        fdr_q=fdr_q
    )
    
    # 3. Save to disk for future runs
    ds_stats.to_netcdf(output_path)
    
    return ds_stats

def compare_warming_levels_regional(ds_1, ds_2, gmst_1, gmst_2, month, fdr_q=0.05):
    """
    Compare two warming levels for all variables using a t-test and FDR control,
    aggregated at the IPCC AR6 regional level using area-weighted means.
    """
    # 1. Define the IPCC AR6 Land Regions mask
    print("Applying IPCC AR6 regional mask...")
    ar6_regions = regionmask.defined_regions.ar6.land
    mask = ar6_regions.mask(ds_1.lon, ds_1.lat)
    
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
            "fdr_q": fdr_q
        }
    )

    return ds_stats

###

def process_benchmark_data(emulator_path, baseline_path, output_dir, output_file_emulated, output_file_base):
    """
    Loads raw data, applies patches (units/NaNs), computes metrics,
    and returns two lightweight datasets ready for plotting.
    
    Returns:
    --------
    ds_metrics_new : xr.Dataset
        Contains {var}_mean, {var}_std, {var}_p95 for the new emulator.
    ds_metrics_base : xr.Dataset
        Contains {var}_mean, {var}_std, {var}_p95 for the baseline.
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

        """
        # B. Precip: kg m-2 s-1 -> mm/day
        if var == 'pr':
            # Check Baseline
            if ds_base_raw[var].mean() < 0.1:
                ds_base_raw[var] = ds_base_raw[var] * 86400
            # Check New Emulator
            if ds_new_raw[var].mean() < 0.1:
                ds_new_raw[var] = ds_new_raw[var] * 86400
        """

        # --- 3. Compute Metrics ---
        
        # New Emulator
        ds_metrics_new[f"{var}_mean"] = ds_new_raw[var].mean(dim=['time', 'member']).compute()
        ds_metrics_new[f"{var}_std"]  = ds_new_raw[var].std(dim='time').mean(dim='member').compute()
        ds_metrics_new[f"{var}_p95"]  = ds_new_raw[var].quantile(0.95, dim=['time', 'member']).compute()
        
        # Baseline
        ds_metrics_base[f"{var}_mean"] = ds_base_raw[var].mean(dim=['time', 'member']).compute()
        ds_metrics_base[f"{var}_std"]  = ds_base_raw[var].std(dim='time').mean(dim='member').compute()
        ds_metrics_base[f"{var}_p95"]  = ds_base_raw[var].quantile(0.95, dim=['time', 'member']).compute()

    ds_metrics_new.to_netcdf(output_path_emulated)
    ds_metrics_base.to_netcdf(output_path_base)

    return 

def load_seasonal_data(target_scenarios):
    scenario_datasets = []

    for scenario in target_scenarios:
        season_datasets = []
        processed_dir = f"data/emulated/processed/scenario/EPPA_{scenario}"
        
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

def compute_cumulative_heat_stress(emulator, scenario_gmst_dict, years,
                                   output_dir, output_file, threshold=31.0):
    """
    Computes the cumulative Wet Bulb Degree-Days (WBDD) > Threshold 
    across all months, saving incrementally as xarray datasets to allow resuming.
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