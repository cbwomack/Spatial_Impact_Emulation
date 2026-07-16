# Imports
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from cmcrameri import cm
import cmocean

import regionmask
import xarray as xr
import matplotlib.pyplot as plt

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.util import add_cyclic_point


def plot_benchmark_metrics(ds_new, ds_base, save=False, save_path=None):
    """
    Plots the pre-computed benchmark metrics.
    
    Parameters:
    -----------
    ds_new : xr.Dataset
        Output from process_benchmark_data (New Emulator metrics)
    ds_base : xr.Dataset
        Output from process_benchmark_data (Baseline metrics)
    """
    vars_to_plot = ['tas', 'pr', 'hurs', 'sfcWind']
    var_titles = {
        'tas': '[°C]', 'hurs': '[%]', 
        'pr': '[mm/day]', 'sfcWind': '[m/s]'
    }
    var_names = ['Temperature', 'Precipitation', 'Relative Humidity', 'Wind Speed']
    
    fig, axes = plt.subplots(8, 3, figsize=(18, 30), 
                             subplot_kw={'projection': ccrs.Robinson()})
    plt.subplots_adjust(hspace=0.35, wspace=0.01)

    for i, var in enumerate(vars_to_plot):
        # 1. Retrieve Data
        try:
            mean_new = ds_new[f"{var}_mean"]
            mean_base = ds_base[f"{var}_mean"]
            std_new  = ds_new[f"{var}_std"]
            std_base = ds_base[f"{var}_std"]
            p95_new  = ds_new[f"{var}_p95"]
            p95_base = ds_base[f"{var}_p95"]
        except KeyError:
            print(f"Skipping {var} (missing from processed data)")
            continue

        def get_limits(ds1, ds2, var_name, metric, symmetric=False):
            """Calculates shared vmin/vmax, with optional symmetry for temperature."""
            v_min = float(min(ds1[f"{var_name}_{metric}"].min(), ds2[f"{var_name}_{metric}"].min()))
            v_max = float(max(ds1[f"{var_name}_{metric}"].max(), ds2[f"{var_name}_{metric}"].max()))
            
            if symmetric and var_name == 'tas':
                abs_max = max(abs(v_min), abs(v_max))
                return (-abs_max, abs_max)
            
            return (v_min, v_max)

        # 2. Determine Limits (Shared Colorbar)
        lims = {
            'mean': get_limits(ds_new, ds_base, var, 'mean', symmetric=True),
            'p95':  get_limits(ds_new, ds_base, var, 'p95',  symmetric=True),
            'std':  get_limits(ds_new, ds_base, var, 'std',  symmetric=False)
        }

        # 3. Plotting Helper
        def plot_map(ax, data, title, vmin, vmax, cmap):
            # Cyclic point
            data_cyc, lon_cyc = add_cyclic_point(data.values, coord=data['lon'])
            im = ax.pcolormesh(lon_cyc, data['lat'], data_cyc, 
                               transform=ccrs.PlateCarree(), 
                               cmap=cmap, vmin=vmin, vmax=vmax)
            ax.coastlines(linewidth=0.5)
            ax.set_title(title, fontsize=12, fontweight='bold')
            return im

        # Colormaps
        if var == 'tas':
            cmap_mean, cmap_std, cmap_p95 = cm.vik, cm.lipari_r, cm.vik
        elif var == 'pr':
            cmap_mean, cmap_std, cmap_p95 = cm.navia_r, cm.grayC_r, cm.tokyo_r
        elif var == 'hurs':
            cmap_mean, cmap_std, cmap_p95 = cm.oslo_r, 'Purples', cm.acton_r
        else:
            cmap_mean, cmap_std, cmap_p95 = cmocean.cm.speed, cm.nuuk_r, cm.turku_r

        def add_colorbar(fig, ax_top, ax_bottom, im, label):
            """Adds a horizontal colorbar in the gap between two vertical axes."""
            pos_base = ax_top.get_position()
            pos_new = ax_bottom.get_position()
            
            # Calculate exact center between the two plots
            gap_center = (pos_base.y0 + pos_new.y1) / 2
            cax_height = 0.004
            cbar_width = pos_base.width * 0.5
            
            # Create the colorbar axis [left, bottom, width, height]
            cax = fig.add_axes([pos_base.x0 + (pos_base.width - cbar_width)/2, 
                                gap_center - (cax_height/2), 
                                cbar_width, 
                                cax_height])
            
            cb = fig.colorbar(im, cax=cax, orientation='horizontal')
            cb.ax.xaxis.set_ticks_position('top')
            cb.ax.tick_params(labelsize=8, pad=2)
            cb.set_label(label, fontsize=8, labelpad=2)
            return cb

        # Row indices
        row_base = i * 2
        row_new  = i * 2 + 1
        
        # --- Plotting Columns ---
        
        # Col 1: Mean
        if i == 0:
            titles = ["Mean","Standard Deviation","95th Percentile"]
        else:
            titles = ["","",""]
            
        im_mean = plot_map(axes[row_base, 0], mean_base, titles[0], *lims['mean'], cmap=cmap_mean)
        plot_map(axes[row_new, 0], mean_new, "", *lims['mean'], cmap=cmap_mean)

        im_std = plot_map(axes[row_base, 1], std_base, titles[1], *lims['std'], cmap=cmap_std)
        plot_map(axes[row_new, 1], std_new, "", *lims['std'], cmap=cmap_std)

        im_p95 = plot_map(axes[row_base, 2], p95_base, titles[2], *lims['p95'], cmap=cmap_p95)
        plot_map(axes[row_new, 2], p95_new, "", *lims['p95'], cmap=cmap_p95)

        add_colorbar(fig, axes[row_base, 0], axes[row_new, 0], im_mean, var_titles[var])
        add_colorbar(fig, axes[row_base, 1], axes[row_new, 1], im_std, var_titles[var])
        add_colorbar(fig, axes[row_base, 2], axes[row_new, 2], im_p95, var_titles[var])


        # Labels
        axes[row_base, 0].text(-0.05, 0.5, f"IGSM Pattern Scaling", va='center', ha='right', fontsize=12, transform=axes[row_base, 0].transAxes, fontweight='bold', rotation=90)
        axes[row_base, 0].text(-0.125, -0.17, f"{var_names[i]}", va='center', ha='right', fontsize=12, transform=axes[row_base, 0].transAxes, fontweight='bold', rotation=90)
        axes[row_new, 0].text(-0.05, 0.5, f"Generative Emulator", va='center', ha='right', fontsize=12, transform=axes[row_new, 0].transAxes, fontweight='bold', rotation=90)

    if save:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')

def plot_EPPA_emis_and_temp(f, f_emis_dict, f_temp_dict, EPPA_sheets, save=False, save_path=None):
    """
    Create plots of emissions (EPPA) and temperatures (FaIR)
    for a set of scenarios.
    """
    colors = [cm.osloS, cm.lajollaS]
    fig, axes = plt.subplots(1, 2, figsize=(12,4), constrained_layout=True)
    for j in range(2):
        if j == 0:
            to_plot = f_emis_dict.copy()
            idx = 1
        else:
            to_plot = f_temp_dict.copy()
            idx = 0

        for i, sheet_name in enumerate(EPPA_sheets):
            if sheet_name == 'Ref':
                c = 'k'
            else:
                cmap = colors[(i - 1)]
                c = cmap(i + 2)

            f_ensemble = to_plot[sheet_name]
            med = np.median(f_ensemble, axis=1)
            lower = np.percentile(f_ensemble, 2.5, axis=1)
            upper = np.percentile(f_ensemble, 97.5, axis=1)

            axes[j].fill_between(f.timebounds[idx:], lower, upper, color=c, alpha=0.5)
            axes[j].plot(f.timebounds[idx:], med, c=c, label=sheet_name)

        axes[j].grid(linestyle='--', alpha=0.3, zorder=0)
        axes[j].set_xlim([2021, 2100])
        axes[j].set_xlabel('Year', fontsize=14)
        if j == 0:
            axes[j].set_ylabel(r'Emissions [Gt CO$_{2,\text{equiv}}$]', fontsize=14)
            axes[j].legend(fontsize=12, loc='upper left')
        else:
            axes[j].set_ylim([1, 4])
            axes[j].set_ylabel(r'Temperature anomaly [$^\circ$C]', fontsize=14)

    if save:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')

def plot_significance_map(ds, variable, ax=None, cmap=None, vmin=None, vmax=None):
    """
    Plot a single variable's difference with significance hatching,
    and append the area-weighted percentage of significant change.
    """
    
    # --- Smart Variable Detection ---
    if variable not in ds:
        if f"{variable}_diff" in ds:
            plot_var = f"{variable}_diff"
            sig_var = f"{variable}_significant"
        else:
            raise KeyError(f"Variable '{variable}' or '{variable}_diff' not found in dataset.")
    else:
        plot_var = variable
        base_name = variable.replace('_diff', '')
        sig_var = f"{base_name}_significant"
    
    if cmap is None:
        if 'tas' in plot_var: cmap = 'RdBu_r'   
        elif 'pr' in plot_var: cmap = 'BrBG'    
        elif 'hurs' in plot_var: cmap = 'BrBG'
        else: cmap = 'viridis'

    # =================================================================
    # NEW: Map 1D Regional Data back to a 2D Grid
    # =================================================================
    # Create a standard 1x1 degree grid
    grid_lon = np.arange(-179.5, 180, 1)
    grid_lat = np.arange(-89.5, 90, 1)
    
    # Generate the AR6 mask for this standard grid
    ar6_mask = regionmask.defined_regions.ar6.land.mask(grid_lon, grid_lat).values
    
    # Initialize empty 2D arrays with NaNs (oceans will remain NaN)
    data_2d = np.full(ar6_mask.shape, np.nan)
    sig_2d = np.full(ar6_mask.shape, np.nan)
    
    # Fill the polygons with the regional values
    for r_idx in ds['region'].values:
        val = ds[plot_var].sel(region=r_idx).item()
        sig = ds[sig_var].sel(region=r_idx).item()
        data_2d[ar6_mask == r_idx] = val
        sig_2d[ar6_mask == r_idx] = sig
        
    # Convert back to xarray so your original code works seamlessly
    data = xr.DataArray(data_2d, coords=[grid_lat, grid_lon], dims=['lat', 'lon'])
    sig_da = xr.DataArray(sig_2d, coords=[grid_lat, grid_lon], dims=['lat', 'lon'])
    
    # Reassign variables to match your original variable names
    mask = sig_2d
    lat = data['lat']
    lon = data['lon']
    # =================================================================

    # --- Calculate Area-Weighted Significance ---
    weights = np.cos(np.deg2rad(lat))
    
    weights_2d = weights.broadcast_like(sig_da)
    total_area = weights_2d.where(sig_da.notnull()).sum()
    sig_area = weights_2d.where(sig_da == 1).sum()
    pct_sig = (sig_area / total_area).item() * 100

    data_cyc, lon_cyc = add_cyclic_point(data, coord=lon)
    mask_cyc, _ = add_cyclic_point(mask, coord=lon)

    # --- Setup Plot ---
    if ax is None:
        fig = plt.figure(figsize=(10, 5))
        ax = plt.axes(projection=ccrs.Robinson())
    
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8)

    ax.add_geometries(
        regionmask.defined_regions.ar6.land.polygons,
        crs=ccrs.PlateCarree(),
        facecolor='none',
        edgecolor='black',
        linewidth=0.8,
        alpha=0.6
    )

    # --- Plot Data ---
    if vmax is None:
        vmax = np.max(np.abs(data.values[~np.isnan(data.values)])) # Added simple NaN safeguard
        if vmax == 0 or np.isnan(vmax): vmax = 0.1 
    if vmin is None:
        vmin = -vmax
    if vmax == 0: vmax = 0.1 
    
    im = ax.pcolormesh(lon_cyc, lat, data_cyc, transform=ccrs.PlateCarree(),
                       cmap=cmap, vmin=-vmax, vmax=vmax, shading='auto')

    # --- Overlay Significance ---
    ax.contourf(lon_cyc, lat, mask_cyc, levels=[0.5, 1.5], transform=ccrs.PlateCarree(),
                colors='none', hatches=['...'])

    # --- Add Significance Text ---
    ax.text(0.5, -0.10, f"Sig. area: {pct_sig:.2f}%", 
            transform=ax.transAxes, ha='center', va='top', fontsize=11)
    
    return im

def plot_4x4_panel(ds_jan_A, ds_jan_B, ds_jul_A, ds_jul_B, save=False, save_path=None):
    """
    Plots a 4-variable x 4-column grid.
    Columns: [Jan Comp A] [Jan Comp B]  |spacer|  [Jul Comp A] [Jul Comp B]
    """
    
    variables = [
        ('tas', 'Temperature', cm.vik),
        ('pr', 'Precipitation', cm.broc_r),
        ('hurs', 'Relative Humidity', cm.bam),
        ('sfcWind', 'Wind Speed', cm.cork)
    ]

    var_titles = {
        'tas': '[°C]', 'hurs': '[%]', 
        'pr': '[mm/day]', 'sfcWind': '[m/s]'
    }
    
    col_labels = [
        "Jan: Ref vs. 1.5°C", 
        "Jan: 2.0°C vs. 1.5°C", 
        "", 
        "Jul: Ref vs. 1.5°C", 
        "Jul: 2.0°C vs. 1.5°C"
        ]

    fig = plt.figure(figsize=(20, 10)) 
    
    # Increased hspace from 0.05 to 0.20 to make room for the significance text
    gs = gridspec.GridSpec(4, 5, figure=fig, 
                           width_ratios=[1, 1, 0.1, 1, 1],
                           wspace=0.05, 
                           hspace=0.20)  

    for row_idx, (var_code, var_name, cmap) in enumerate(variables):
        
        datasets = [ds_jan_A, ds_jan_B, ds_jul_A, ds_jul_B]
        grid_cols = [0, 1, 3, 4] 
        
        all_values = []
        for ds in datasets:
            v_name = var_code if var_code in ds else f"{var_code}_diff"
            all_values.append(np.max(np.abs(ds[v_name].values)))
        
        row_vmax = max(all_values)
        if row_vmax == 0: row_vmax = 0.1

        ims = [] 
        for i, (ds, col_idx) in enumerate(zip(datasets, grid_cols)):
            ax = fig.add_subplot(gs[row_idx, col_idx], projection=ccrs.Robinson())
            
            im = plot_significance_map(
                ds, 
                variable=var_code, 
                ax=ax, 
                cmap=cmap,
                vmin=-row_vmax, 
                vmax=row_vmax,
                title=None 
            )
            ims.append(im)
            
            if row_idx == 0:
                ax.set_title(col_labels[col_idx], fontsize=14, pad=15, fontweight='bold')

            if col_idx == 0:
                ax.text(-0.07, 0.55, var_name, va='center', ha='right', 
                        rotation='vertical', transform=ax.transAxes, 
                        fontsize=12, fontweight='bold')

        cbar = fig.colorbar(ims[-1], ax=[fig.axes[i] for i in range(len(fig.axes)-4, len(fig.axes))], 
                            orientation='vertical', pad=0.02, shrink=0.8, aspect=20)
        
        cbar.ax.set_ylabel(var_titles[var_code], fontsize=10)
    
    if save:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')