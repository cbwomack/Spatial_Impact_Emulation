# Imports
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
from cartopy.util import add_cyclic_point
from cmcrameri import cm
import cmocean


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