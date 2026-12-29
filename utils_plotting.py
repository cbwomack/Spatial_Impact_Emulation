# ============================================================
# Author: Christopher B. Womack
# Coding assistance provided by Gemini Neon and Claude Opus 5.5.
# Responsibility for the final manuscript/code lies entirely with the authors.
# GAI tools are not listed as authors and do not bear responsibility for the
# final outcomes.
# ============================================================

# Core
import numpy as np
import xarray as xr
import os
import warnings

# Plotting
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe

# Scientific color maps
# https://www.fabiocrameri.ch/colourmaps/
from cmcrameri import cm
import cmocean

# Geospatial
import cartopy
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.util import add_cyclic_point
import regionmask

# Region and map files live in the repo, so runs need no download
GEO_CACHE_DIR: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "geo_cache")
regionmask.set_options(cache_dir=os.path.join(GEO_CACHE_DIR, "regionmask"))
cartopy.config['data_dir'] = os.path.join(GEO_CACHE_DIR, "cartopy")

# Interpolation
from scipy.interpolate import interp1d

# ============================================================
# Part A: Benchmarking the MIT Earth Sampler against MIT IGSM outputs
# ============================================================

def plot_benchmark_metrics(
    ds_new: xr.Dataset,
    ds_base: xr.Dataset,
    save_path: str | None = None,
    diff: bool = False,
) -> None:
    """
    Plots the pre-computed benchmark metrics. If `diff` is True, the lower row
    of each variable shows the baseline-minus-emulator difference (using a
    diverging colormap centered at 0 and its own colorbar) instead of the raw
    emulator field.

    Parameters:
    -----------
    ds_new : xr.Dataset
        Output from process_benchmark_data (New Emulator metrics)
    ds_base : xr.Dataset
        Output from process_benchmark_data (Baseline metrics)
    diff : bool
        If True, plot IGSM - MIT Earth Sampler differences instead of the raw
        emulator fields.
    """
    vars_to_plot = ['tas', 'pr', 'hurs', 'sfcWind']
    var_titles = {
        'tas': '[°C]', 'hurs': '[%]',
        'pr': '[mm/day]', 'sfcWind': '[m/s]'
    }
    var_names = ['Temperature', 'Precipitation', 'Relative Humidity', 'Wind Speed']
    diff_cmaps = {'tas': cm.vik, 'pr': cm.broc, 'hurs': cm.bam, 'sfcWind': cm.cork}

    fig, axes = plt.subplots(8, 3, figsize=(18, 30),
                             subplot_kw={'projection': ccrs.Robinson()})
    plt.subplots_adjust(hspace=0.35, wspace=0.01)

    for i, var in enumerate(vars_to_plot):
        # 1. Retrieve Data
        try:
            def reduce_to_2d(da):
                extra_dims = [d for d in da.dims if d not in ['lat', 'lon']]
                return da.mean(dim=extra_dims) if extra_dims else da

            mean_new  = reduce_to_2d(ds_new[f"{var}_mean"])
            mean_base = reduce_to_2d(ds_base[f"{var}_mean"])
            std_new   = reduce_to_2d(ds_new[f"{var}_std"])
            std_base  = reduce_to_2d(ds_base[f"{var}_std"])
            p95_new   = reduce_to_2d(ds_new[f"{var}_p95"])
            p95_base  = reduce_to_2d(ds_base[f"{var}_p95"])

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

        def get_diff_limits(diff_da):
            """Calculates vmin/vmax centered at 0 from a difference field."""
            abs_max = float(np.abs(diff_da.values).max())
            if abs_max == 0: abs_max = 0.1
            return (-abs_max, abs_max)

        # 2. Determine Limits (Shared Colorbar)
        lims = {
            'mean': get_limits(ds_new, ds_base, var, 'mean', symmetric=True),
            'p95':  get_limits(ds_new, ds_base, var, 'p95',  symmetric=True),
            'std':  get_limits(ds_new, ds_base, var, 'std',  symmetric=False)
        }

        # 2b. Compute differences (IGSM - MIT Earth Sampler) if requested
        # NOTE: the emulator grid's lat/lon coords are stored as float32 while the
        # baseline's are float64 - the same physical grid, but not bit-identical, so
        # subtracting the DataArrays directly would align on lat/lon labels and silently
        # produce an empty (0-size) result. Subtract the raw arrays instead (both are on
        # the same (lat, lon) grid by construction) and reattach the baseline's coords.
        if diff:
            diff_mean = mean_base.copy(data=mean_base.values - mean_new.values)
            diff_std  = std_base.copy(data=std_base.values - std_new.values)
            diff_p95  = p95_base.copy(data=p95_base.values - p95_new.values)

            diff_lims = {
                'mean': get_diff_limits(diff_mean),
                'std':  get_diff_limits(diff_std),
                'p95':  get_diff_limits(diff_p95),
            }
            diff_cmap = diff_cmaps[var]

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

        def add_colorbar_below(fig, ax, im, label):
            """Adds a horizontal colorbar directly beneath a single axes,
            styled to match `add_colorbar`."""
            pos = ax.get_position()
            cax_height = 0.004
            cbar_width = pos.width * 0.5
            gap = 0.012

            cax = fig.add_axes([pos.x0 + (pos.width - cbar_width)/2,
                                pos.y0 - gap - cax_height,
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
        im_std = plot_map(axes[row_base, 1], std_base, titles[1], *lims['std'], cmap=cmap_std)
        im_p95 = plot_map(axes[row_base, 2], p95_base, titles[2], *lims['p95'], cmap=cmap_p95)

        add_colorbar(fig, axes[row_base, 0], axes[row_new, 0], im_mean, var_titles[var])
        add_colorbar(fig, axes[row_base, 1], axes[row_new, 1], im_std, var_titles[var])
        add_colorbar(fig, axes[row_base, 2], axes[row_new, 2], im_p95, var_titles[var])

        if diff:
            im_diff_mean = plot_map(axes[row_new, 0], diff_mean, "", *diff_lims['mean'], cmap=diff_cmap)
            im_diff_std  = plot_map(axes[row_new, 1], diff_std, "", *diff_lims['std'], cmap=diff_cmap)
            im_diff_p95  = plot_map(axes[row_new, 2], diff_p95, "", *diff_lims['p95'], cmap=diff_cmap)

            add_colorbar_below(fig, axes[row_new, 0], im_diff_mean, var_titles[var])
            add_colorbar_below(fig, axes[row_new, 1], im_diff_std, var_titles[var])
            add_colorbar_below(fig, axes[row_new, 2], im_diff_p95, var_titles[var])
        else:
            plot_map(axes[row_new, 0], mean_new, "", *lims['mean'], cmap=cmap_mean)
            plot_map(axes[row_new, 1], std_new, "", *lims['std'], cmap=cmap_std)
            plot_map(axes[row_new, 2], p95_new, "", *lims['p95'], cmap=cmap_p95)

        # Labels
        row_new_label = "IGSM - Earth Sampler" if diff else "MIT Earth Sampler"
        axes[row_base, 0].text(-0.05, 0.5, f"IGSM Pattern Scaling", va='center', ha='right', fontsize=12, transform=axes[row_base, 0].transAxes, fontweight='bold', rotation=90)
        axes[row_base, 0].text(-0.125, -0.17, f"{var_names[i]}", va='center', ha='right', fontsize=12, transform=axes[row_base, 0].transAxes, fontweight='bold', rotation=90)
        axes[row_new, 0].text(-0.05, 0.5, row_new_label, va='center', ha='right', fontsize=12, transform=axes[row_new, 0].transAxes, fontweight='bold', rotation=90)

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')

BENCHMARK_METRIC_TITLES = {
    'interannual_std': 'Year-to-Year Std. Dev.',
    'spread': 'Spread Across Realizations',
    'anom_p95': '95th Percentile of Anomalies',
}

# Shared log2 scale of the IGSM / MIT EarthSampler ratio maps
RATIO_LOG2_RANGE: tuple[float, float] = (-6.0, 2.0)
RATIO_TICKS: dict[int, str] = {-6: '1/64', -4: '1/16', -2: '1/4', -1: '1/2', 0: '1', 1: '2', 2: '4'}
BENCHMARK_ES_COLOR = '#2a6fb0'
BENCHMARK_IGSM_COLOR = '#262626'

def plot_benchmark_comparison(
    ds_new: xr.Dataset,
    ds_base: xr.Dataset,
    metrics: list[str] | None = None,
    land_mask: np.ndarray | None = None,
    sampling_range: tuple[float, float] | None = None,
    cell_series: dict | None = None,
    save_path: str | None = None,
) -> dict[str, dict[str, dict[str, float]]]:
    """
    Plots deseasonalized variability metrics (from `utils.process_benchmark_data`
    with `deseasonalize=True`). For each variable, the first column shows MIT
    EarthSampler for `metrics[0]`, and one further column for each metric shows
    the ratio IGSM / MIT EarthSampler on a shared log scale.

    `cell_series` adds a top panel with the monthly departures at one grid cell
    (from `utils.benchmark_cell_departures`), as a dict with 'emulator' and
    'igsm' (member, month) arrays, 'start_year', 'location', and 'ylabel'.

    Returns area-weighted statistics of each ratio over land (all cells without
    `land_mask`): median, 25th and 75th percentiles, and, with `sampling_range`,
    the percentage of the area outside that range.
    """
    if metrics is None:
        metrics = ['interannual_std', 'spread']

    vars_to_plot = ['tas', 'pr', 'hurs', 'sfcWind']
    var_units = {'tas': '[°C]', 'hurs': '[%]', 'pr': '[mm/day]', 'sfcWind': '[m/s]'}
    var_names = ['Temperature', 'Precipitation', 'Relative Humidity', 'Wind Speed']
    raw_cmaps = {'tas': cm.lipari_r, 'pr': cm.grayC_r, 'hurs': 'Purples', 'sfcWind': cm.nuuk_r}
    # Cut vik so that a ratio of 1 sits at its neutral midpoint and each doubling has the same color step
    lo2, hi2 = RATIO_LOG2_RANGE
    ratio_cmap = mcolors.ListedColormap(cm.vik(np.linspace(0.0, 0.5 + 0.5 * hi2 / -lo2, 256)))
    ratio_norm = mcolors.Normalize(vmin=lo2, vmax=hi2)

    n_rows, n_cols = len(vars_to_plot), 1 + len(metrics)
    fig_w, fig_h = 6 * n_cols, 3.4 * n_rows + (0.8 if cell_series is None else 4.8)
    fig = plt.figure(figsize=(fig_w, fig_h))
    if cell_series is None:
        map_gs = gridspec.GridSpec(n_rows, n_cols, figure=fig, hspace=0.45, wspace=0.03)
    else:
        outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[0.9, n_rows], hspace=0.22)
        map_gs = gridspec.GridSpecFromSubplotSpec(n_rows, n_cols, subplot_spec=outer[1],
                                                  hspace=0.45, wspace=0.03)
    axes = np.array([[fig.add_subplot(map_gs[i, j], projection=ccrs.Robinson())
                      for j in range(n_cols)] for i in range(n_rows)])

    def to_2d(da: xr.DataArray) -> xr.DataArray:
        extra_dims = [d for d in da.dims if d not in ['lat', 'lon']]
        return da.mean(dim=extra_dims) if extra_dims else da

    def plot_map(ax, values, lat, lon, cmap, **kwargs):
        data_cyc, lon_cyc = add_cyclic_point(values, coord=lon)
        im = ax.pcolormesh(lon_cyc, lat, data_cyc, transform=ccrs.PlateCarree(), cmap=cmap, **kwargs)
        ax.coastlines(linewidth=0.5)
        return im

    def add_colorbar_below(ax, im, label, extend='neither'):
        pos = ax.get_position()
        cbar_width = pos.width * 0.5
        cax = fig.add_axes([pos.x0 + (pos.width - cbar_width) / 2, pos.y0 - 0.4 / fig_h,
                            cbar_width, 0.1 / fig_h])
        cb = fig.colorbar(im, cax=cax, orientation='horizontal', extend=extend)
        cb.ax.xaxis.set_ticks_position('top')
        cb.ax.tick_params(labelsize=8, pad=2)
        cb.set_label(label, fontsize=8, labelpad=2)

    def area_stats(ratio: np.ndarray, weights: np.ndarray, sel: np.ndarray) -> dict[str, float]:
        ok = sel & np.isfinite(ratio) & (ratio > 0)
        v, w = ratio[ok], weights[ok]
        order = np.argsort(v)
        cdf = np.cumsum(w[order]) / w.sum()
        stats = {f"p{q}": float(np.interp(q / 100, cdf, v[order])) for q in (25, 50, 75)}
        stats['median'] = stats.pop('p50')
        if sampling_range is not None:
            outside = (v < sampling_range[0]) | (v > sampling_range[1])
            stats['outside_sampling_pct'] = float(100 * w[outside].sum() / w.sum())
        return stats

    ratio_stats: dict[str, dict[str, dict[str, float]]] = {}
    raw_ims, ratio_im = [], None

    for i, var in enumerate(vars_to_plot):
        # Raw arrays: the emulator grid stores float32 coords and the baseline float64
        new = {m: to_2d(ds_new[f"{var}_{m}"]) for m in metrics}
        base = {m: to_2d(ds_base[f"{var}_{m}"]).values for m in metrics}
        lat, lon = new[metrics[0]]['lat'].values, new[metrics[0]]['lon'].values
        weights = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], (len(lat), len(lon)))
        sel = np.ones(weights.shape, dtype=bool) if land_mask is None else land_mask

        first = new[metrics[0]].values
        raw_ims.append(plot_map(axes[i, 0], first, lat, lon, raw_cmaps[var],
                                vmin=0.0, vmax=float(np.nanpercentile(first, 99.5))))
        axes[i, 0].text(-0.06, 0.5, var_names[i], va='center', ha='right', fontsize=12,
                        transform=axes[i, 0].transAxes, fontweight='bold', rotation=90)

        ratio_stats[var] = {}
        for j, m in enumerate(metrics, start=1):
            with np.errstate(divide='ignore', invalid='ignore'):
                ratio = base[m] / new[m].values
            ratio_stats[var][m] = area_stats(ratio, weights, sel)
            with np.errstate(divide='ignore', invalid='ignore'):
                ratio_im = plot_map(axes[i, j], np.log2(ratio), lat, lon, ratio_cmap, norm=ratio_norm)
            region = 'Land' if land_mask is not None else 'Area'
            axes[i, j].text(0.5, -0.03, f"{region} median: {ratio_stats[var][m]['median']:.2f}",
                            transform=axes[i, j].transAxes, fontsize=10, ha='center', va='top')

        if i == 0:
            axes[i, 0].set_title(f"MIT EarthSampler\n{BENCHMARK_METRIC_TITLES[metrics[0]]}",
                                 fontsize=12, fontweight='bold')
            for j, m in enumerate(metrics, start=1):
                axes[i, j].set_title(f"IGSM / MIT EarthSampler\n{BENCHMARK_METRIC_TITLES[m]}",
                                     fontsize=12, fontweight='bold')

    # Colorbars need the map extents after the equal-aspect adjustment
    for ax in axes.flat:
        ax.apply_aspect()
    for i, var in enumerate(vars_to_plot):
        add_colorbar_below(axes[i, 0], raw_ims[i], var_units[var], extend='max')
    # One vertical colorbar serves all ratio maps
    top, bottom = axes[0, -1].get_position(), axes[-1, -1].get_position()
    cax = fig.add_axes([top.x1 + 0.25 / fig_w, bottom.y0, 0.15 / fig_w, top.y1 - bottom.y0])
    cb = fig.colorbar(ratio_im, cax=cax, orientation='vertical', extend='both')
    cb.set_ticks(list(RATIO_TICKS))
    cb.set_ticklabels(list(RATIO_TICKS.values()))
    cb.ax.tick_params(labelsize=10)
    cb.set_label('Ratio IGSM / MIT EarthSampler (log scale)', fontsize=12)

    if cell_series is not None:
        ax_ts = fig.add_subplot(outer[0])
        es, igsm = cell_series['emulator'], cell_series['igsm']
        t = cell_series['start_year'] + (np.arange(es.shape[1]) + 0.5) / 12
        lo, hi = np.percentile(es, [5, 95], axis=0)
        ax_ts.fill_between(t, lo, hi, color=BENCHMARK_ES_COLOR, alpha=0.25, lw=0,
                           label=f"MIT EarthSampler: 5–95% range of {es.shape[0]} realizations")
        ax_ts.plot(t, es[0], color=BENCHMARK_ES_COLOR, lw=1.0, label="MIT EarthSampler: one realization")
        for k, member in enumerate(igsm):
            ax_ts.plot(t, member, color=BENCHMARK_IGSM_COLOR, lw=0.6, alpha=0.5,
                       label=f"IGSM: {igsm.shape[0]} members" if k == 0 else None)
        ax_ts.axhline(0.0, color='0.6', lw=0.6, zorder=0)
        n_years = es.shape[1] // 12
        ax_ts.set_xticks(np.arange(cell_series['start_year'], cell_series['start_year'] + n_years + 1))
        ax_ts.set_xlim(t[0] - 0.5 / 12, t[-1] + 0.5 / 12)
        y_max = float(np.nanmax(np.abs([lo, hi, es[0], *igsm])))
        ax_ts.set_ylim(-1.1 * y_max, 1.45 * y_max)
        ax_ts.set_xlabel("Year", fontsize=12)
        ax_ts.set_ylabel(cell_series['ylabel'], fontsize=12)
        ax_ts.set_title(cell_series['location'], fontsize=12, fontweight='bold')
        ax_ts.grid(True, axis='y', color='0.9', lw=0.6)
        ax_ts.spines[['top', 'right']].set_visible(False)
        # The overlapping IGSM members read as one thick black line, so the legend shows them that way
        handles, labels = ax_ts.get_legend_handles_labels()
        handles[-1] = plt.Line2D([], [], color=BENCHMARK_IGSM_COLOR, lw=2.5)
        ax_ts.legend(handles, labels, loc='upper left', ncol=3, fontsize=10, frameon=False)
        ax_ts.text(-0.06, 1.04, "(a)", transform=ax_ts.transAxes, fontsize=16, fontweight='bold', va='bottom')
        axes[0, 0].text(-0.16, 1.18, "(b)", transform=axes[0, 0].transAxes, fontsize=16, fontweight='bold',
                        va='bottom')

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')

    return ratio_stats

# ============================================================
# Part B: EPPA ensemble emulation and regional climatological comparisons
# ============================================================

def plot_EPPA_emis_and_temp(
    f: "FAIR",
    f_emis_dict: dict[str, np.ndarray],
    f_temp_dict: dict[str, np.ndarray],
    EPPA_sheets: list[str],
    fig: plt.Figure | None = None,
    save_path: str | None = None,
    legend_labels: dict[str, str] | None = None,
) -> None:
    """
    Create plots of emissions (EPPA) and temperatures (FaIR)
    for a set of scenarios. `legend_labels` maps sheet names to display labels.
    """

    if fig is None:
        fig = plt.figure(figsize=(12,4))

    gs = fig.add_gridspec(1, 4, width_ratios=[0.03, 1, 1, 0.03], wspace=0.15)
    axes = [fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])]

    labels = ['(a)', '(b)']

    colors = [cm.osloS, cm.lajollaS]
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
            label = legend_labels.get(sheet_name, sheet_name) if legend_labels else sheet_name
            axes[j].plot(f.timebounds[idx:], med, c=c, label=label)

        axes[j].grid(linestyle='--', alpha=0.3, zorder=0)
        axes[j].set_xlim([2021, 2100])
        axes[j].set_xlabel('Year', fontsize=14)

        axes[j].text(-0.075, 1.0, labels[j], transform=axes[j].transAxes,
                     fontsize=16, fontweight='bold', va='bottom', ha='right')

        if j == 0:
            axes[j].set_ylabel(r'Emissions [Gt CO$_{2,\text{equiv}}$]', fontsize=14)
            axes[j].legend(fontsize=12, loc='upper left')
        else:
            axes[j].set_ylim([1, 4])
            axes[j].set_ylabel(r'Temperature anomaly [$^\circ$C]', fontsize=14)

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')

def regional_to_grid(
    ds: xr.Dataset,
    plot_var: str,
    sig_var: str,
    land_only: bool = False,
) -> tuple[xr.DataArray, xr.DataArray, float]:
    """
    Maps regional values and significance flags back onto a 1x1 degree grid
    via the IPCC AR6 land-region polygons. Returns the gridded values, the
    gridded significance flags, and the area-weighted percentage of the
    covered area with significant change. If `land_only` is True, ocean cells
    inside the polygons stay NaN and are excluded from the percentage.
    """
    grid_lon = np.arange(-179.5, 180, 1)
    grid_lat = np.arange(-89.5, 90, 1)

    ar6_mask = regionmask.defined_regions.ar6.land.mask(grid_lon, grid_lat).values
    if land_only:
        land = regionmask.defined_regions.natural_earth_v5_0_0.land_110.mask(grid_lon, grid_lat).values
        ar6_mask = np.where(np.isnan(land), np.nan, ar6_mask)

    # Cells outside the polygons remain NaN
    data_2d = np.full(ar6_mask.shape, np.nan)
    sig_2d = np.full(ar6_mask.shape, np.nan)
    for r_idx in ds['region'].values:
        data_2d[ar6_mask == r_idx] = ds[plot_var].sel(region=r_idx).item()
        sig_2d[ar6_mask == r_idx] = ds[sig_var].sel(region=r_idx).item()

    data = xr.DataArray(data_2d, coords=[grid_lat, grid_lon], dims=['lat', 'lon'])
    sig_da = xr.DataArray(sig_2d, coords=[grid_lat, grid_lon], dims=['lat', 'lon'])

    weights_2d = np.cos(np.deg2rad(data['lat'])).broadcast_like(sig_da)
    total_area = weights_2d.where(sig_da.notnull()).sum()
    sig_area = weights_2d.where(sig_da == 1).sum()
    pct_sig = (sig_area / total_area).item() * 100

    return data, sig_da, pct_sig

def plot_significance_map(
    ds: xr.Dataset,
    variable: str,
    ax: plt.Axes | None = None,
    cmap: str | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    land_only: bool = False,
):
    """
    Plots a single regionally-aggregated variable's difference (mapped back onto
    a 1x1 degree grid via the IPCC AR6 region polygons) with significance
    hatching, and appends the area-weighted percentage of significant change.
    If `land_only` is True, ocean cells inside the polygons are left blank and
    excluded from the area percentage.
    Returns the plotted mappable (for building a shared colorbar).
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

    data, sig_da, pct_sig = regional_to_grid(ds, plot_var, sig_var, land_only=land_only)
    mask = sig_da.values
    lat = data['lat']
    lon = data['lon']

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

def plot_4x4_panel(
    ds_jan_A: xr.Dataset,
    ds_jan_B: xr.Dataset,
    ds_jul_A: xr.Dataset,
    ds_jul_B: xr.Dataset,
    fig: plt.Figure | None = None,
    save_path: str | None = None,
    land_only: bool = False,
) -> None:
    """
    Plots a 4-variable x 4-column grid.
    Columns: [Jan Comp A] [Jan Comp B]  |spacer|  [Jul Comp A] [Jul Comp B]
    `land_only` is passed to `plot_significance_map`.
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

    if fig is None:
        fig = plt.figure(figsize=(20, 10))

    fig.text(0, 0.99, '(c)', fontsize=16, fontweight='bold', va='bottom', ha='left')

    gs = gridspec.GridSpec(4, 5, figure=fig,
                           width_ratios=[1, 1, 0.025, 1, 1],
                           wspace=0.01,
                           hspace=0.025)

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
                land_only=land_only,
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

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')

def plot_EPPA_regional_emulation(
    f: "FAIR",
    f_emis_dict: dict[str, np.ndarray],
    f_temp_dict: dict[str, np.ndarray],
    EPPA_sheets: list[str],
    ds_jan_A: xr.Dataset,
    ds_jan_B: xr.Dataset,
    ds_jul_A: xr.Dataset,
    ds_jul_B: xr.Dataset,
    save_path: str | None = None,
    land_only: bool = False,
    legend_labels: dict[str, str] | None = None,
) -> None:
    """
    Composite figure combining `plot_EPPA_emis_and_temp` (top row: emissions and
    temperature trajectories) with `plot_4x4_panel` (bottom rows: January/July
    regional significance maps) into a single two-row figure.
    """

    fig = plt.figure(figsize=(16, 14), constrained_layout=True)
    subfigs = fig.subfigures(nrows=2, ncols=1, height_ratios=[1, 2.5])
    plot_EPPA_emis_and_temp(f, f_emis_dict, f_temp_dict, EPPA_sheets, fig=subfigs[0],
                            legend_labels=legend_labels)
    plot_4x4_panel(ds_jan_A, ds_jan_B, ds_jul_A, ds_jul_B, fig=subfigs[1], land_only=land_only)

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()

def plot_regional_histograms(
    ds: xr.Dataset,
    save_path: str | None = None,
    land_mask: xr.DataArray | None = None,
) -> None:
    """
    Plots a 1/5 width map on the left highlighting an IPCC AR6 region,
    and a 4/5 width histogram on the right showing the temperature distribution.
    Expects ds with dimensions: scenario, season, member, lat, lon. If
    `land_mask` (True = land) is given, regional means use land cells only.
    """

    regions_to_plot = ["NWN", "WCE", "SAH", "SEA"]
    ar6_land = regionmask.defined_regions.ar6.land

    mask_2d = ar6_land.mask(ds.lon, ds.lat)
    if land_mask is not None:
        mask_2d = mask_2d.where(land_mask)
    weights = np.cos(np.deg2rad(ds.lat))

    box_colors = ['#E06666', '#6AA84F', '#F6B26B', '#8E7CC3']

    blue_style = { # Winter
        'Ref':   {'fill': '#08519c', 'edge': '#08306b'},
        '2.0C':  {'fill': '#6baed6', 'edge': '#4292c6'},
        '1.5C':  {'fill': '#c6dbef', 'edge': '#9ecae1'}
    }
    red_style = { # Summer
        'Ref':   {'fill': '#a50f15', 'edge': '#67000d'},
        '2.0C':  {'fill': '#fb6a4a', 'edge': '#ef3b2c'},
        '1.5C':  {'fill': '#fcbba1', 'edge': '#fc9272'}
    }

    fig = plt.figure(figsize=(14, 8))
    gs = gridspec.GridSpec(4, 2, width_ratios=[1, 4], wspace=0.02)

    scenario_order = ['Ref', '2.0C', '1.5C']
    hist_axes = []

    # --- Map Window Size (in degrees) ---
    lon_span = 100
    lat_span = 60

    for row_idx, (reg_abbrev, b_color) in enumerate(zip(regions_to_plot, box_colors)):

        # Get region index, polygon, and name
        reg_idx = ar6_land.map_keys(reg_abbrev)
        reg_poly = ar6_land.polygons[reg_idx]

        # Get Centroid to center the map
        centroid_lon = reg_poly.centroid.x
        centroid_lat = reg_poly.centroid.y
        is_northern = centroid_lat >= 0

        # --- Create Axes ---
        local_proj = ccrs.PlateCarree(central_longitude=centroid_lon)
        ax_map = fig.add_subplot(gs[row_idx, 0], projection=local_proj)
        ax_map.set_anchor('E')

        if row_idx == 0:
            ax_hist = fig.add_subplot(gs[row_idx, 1])
        else:
            ax_hist = fig.add_subplot(gs[row_idx, 1], sharex=hist_axes[0])
        hist_axes.append(ax_hist)

        label_letter = chr(97 + row_idx)
        ax_hist.text(0.05, 0.95, f'({label_letter})', transform=ax_hist.transAxes,
                     fontsize=18, fontweight='bold', va='top', ha='right', color='black')

        # ==========================================
        # 1. PLOT ZOOMED MAP (Left Column)
        # ==========================================
        ax_map.add_feature(cfeature.LAND, facecolor='lightgray')
        ax_map.add_feature(cfeature.OCEAN, facecolor='lightblue')
        ax_map.add_feature(cfeature.COASTLINE, linewidth=0.5)
        ax_map.add_feature(cfeature.BORDERS, linestyle=':', linewidth=0.5)

        # Set extent using the centroid and fixed spans
        ax_map.set_extent([
            -lon_span / 2,
            lon_span / 2,
            centroid_lat - lat_span / 2,
            centroid_lat + lat_span / 2
        ], crs=local_proj)

        # Draw the IPCC Region Polygon
        ax_map.add_geometries([reg_poly], crs=ccrs.PlateCarree(),
                              facecolor=b_color, edgecolor='black',
                              linewidth=1.5, alpha=0.6, zorder=5)

        # Update Title to "{region name} ({region_id})"
        ax_map.set_title(f"{reg_abbrev}", fontweight='bold', fontsize=11)

        # ==========================================
        # 2. PLOT HISTOGRAM (Right Column)
        # ==========================================
        for s_name in scenario_order:
            for season in ['DJF', 'JJA']:

                # Verify data exists in the netCDF block before attempting selection
                if s_name not in ds.scenario.values or season not in ds.season.values:
                    continue

                if season == 'DJF':
                    season_type = 'Win.' if is_northern else 'Sum.'
                    colors = blue_style if is_northern else red_style
                else:
                    season_type = 'Sum.' if is_northern else 'Win.'
                    colors = red_style if is_northern else blue_style

                try:
                    # 1. Select the specific scenario and season from the master dataset
                    ds_slice = ds.sel(scenario=s_name, season=season)

                    # 2. Mask out everything except the current AR6 region
                    region_data = ds_slice['tas'].where(mask_2d == reg_idx)

                    # 3. Apply area weights and take the spatial mean
                    region_mean = region_data.weighted(weights).mean(dim=['lat', 'lon'])

                    # 4. Flatten the remaining dimensions (member, and month if it wasn't averaged yet)
                    local_vals = region_mean.values.flatten()

                    # 5. Drop any NaNs
                    local_vals = local_vals[~np.isnan(local_vals)]

                    if len(local_vals) == 0:
                        continue

                except KeyError:
                    continue

                style = colors.get(s_name, {'fill':'gray', 'edge':'black'})
                label = f"{season_type} {s_name}"

                ax_hist.hist(local_vals, bins=25, density=True,
                             color=style['fill'], edgecolor=style['edge'], linewidth=1.2,
                             label=label, histtype='stepfilled', alpha=0.7)

                mean_val = np.mean(local_vals)
                ax_hist.axvline(mean_val, color=style['edge'], linestyle='--', linewidth=1.5, zorder=3)

        ax_hist.set_yticks([])
        ax_hist.spines['top'].set_visible(False)
        ax_hist.spines['right'].set_visible(False)
        ax_hist.spines['left'].set_visible(False)
        ax_hist.grid(axis='x', linestyle=':', alpha=0.4)

        if row_idx < 3:
            ax_hist.tick_params(labelbottom=False)

    # --- Legends and Final Adjustments ---
    h_win_ref = mpatches.Patch(color=blue_style['Ref']['fill'], label='Win. Ref')
    h_win_20  = mpatches.Patch(color=blue_style['2.0C']['fill'], label='Win. 2.0°C')
    h_win_15  = mpatches.Patch(color=blue_style['1.5C']['fill'], label='Win. 1.5°C')

    h_sum_ref = mpatches.Patch(color=red_style['Ref']['fill'], label='Sum. Ref')
    h_sum_20  = mpatches.Patch(color=red_style['2.0C']['fill'], label='Sum. 2.0°C')
    h_sum_15  = mpatches.Patch(color=red_style['1.5C']['fill'], label='Sum. 1.5°C')

    legend_handles = [
        h_win_ref, h_win_20, h_win_15,
        h_sum_ref, h_sum_20, h_sum_15
    ]

    hist_axes[0].legend(handles=legend_handles, loc='upper right', title='Season and Scenario',
                        bbox_to_anchor=(1, 1.25), ncol=2, fontsize=9, frameon=True,
                        columnspacing=1.0, title_fontsize=12, fancybox=True, framealpha=0.8)

    hist_axes[-1].set_xlabel("Temperature (°C)", fontsize=12)

    if save_path:
        fig.savefig(save_path, bbox_inches='tight', dpi=300)

# ============================================================
# Part C: Emulating CMIP7 Wet Bulb Temperature
# ============================================================

def plot_cumulative_stress_panel(
    ds: xr.Dataset,
    scenarios: list[str],
    scenarios_gmst: dict[str, np.ndarray],
    target_years: np.ndarray | None = None,
    interp: bool = False,
    threshold: float = 25,
    save_path: str | None = None,
    legend_labels: list[str] | None = None,
    top_n_regions: int = 15,
    land_mask: xr.DataArray | None = None,
) -> None:
    """
    Plots a 3-panel figure:
    Top Row: [Map A] [Global Time Series]
    Bottom Row: [Regional Bar Chart spanning both columns]
    If `land_mask` (True = land) is given, the time series is the land-average
    cumulative WBDD and the regional bars use land cells only. Otherwise both
    average over all grid cells.
    """
    name_A, name_B = scenarios

    # --- Extract Data from Master Dataset ---
    simulation_years = ds.year.values

    # Extract the final year's cumulative map for both scenarios
    map_A_raw = ds['cumulative_wbdd'].sel(scenario=name_A).isel(year=-1)
    map_B_raw = ds['cumulative_wbdd'].sel(scenario=name_B).isel(year=-1)

    # Extract the global time series
    if land_mask is None:
        ts_raw = {
            name_A: ds['global_avg_cumulative'].sel(scenario=name_A).values,
            name_B: ds['global_avg_cumulative'].sel(scenario=name_B).values
        }
    else:
        land_weights = np.cos(np.deg2rad(ds.lat))
        ts_raw = {
            name: ds['cumulative_wbdd'].sel(scenario=name).where(land_mask)
                    .weighted(land_weights).mean(dim=['lat', 'lon']).values
            for name in (name_A, name_B)
        }

    # --- Interpolation Logic ---
    scale_factor = 1.0
    plot_years = simulation_years
    ts_data = ts_raw

    if interp:
        if target_years is None:
            raise ValueError("Must provide 'target_years' (e.g., np.arange(2020, 2101)) when interp=True")

        dt = np.mean(np.diff(simulation_years))
        scale_factor = dt
        print(f"Interpolating: Scaling cumulative totals by factor {scale_factor:.2f} (Avg timestep)")

        plot_years = target_years
        ts_data = {}
        gmst_data = {}
        for name in scenarios:
            y_sparse = np.array(ts_raw[name])
            f = interp1d(simulation_years, y_sparse * scale_factor, kind='linear', fill_value='extrapolate')
            ts_data[name] = f(target_years)

            y_sparse_gmst = np.array(scenarios_gmst[name])
            f_gmst = interp1d(simulation_years, y_sparse_gmst, kind='linear', fill_value='extrapolate')
            gmst_data[name] = f_gmst(target_years)

    # --- Plotting Setup ---
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.3)

    map_A = map_A_raw * scale_factor
    vmax = np.nanpercentile(map_A.values.flatten(), 99)

    # --- Colormap Adjustment ---
    orig_cmap = cm.lipari
    # 1. Start the main colormap 20% of the way up the spectrum to boost contrast
    upper_colors = orig_cmap(np.linspace(0.35, 1.0, 256))
    custom_cmap = mcolors.LinearSegmentedColormap.from_list('contrast_lipari', upper_colors)
    # 2. Set anything strictly below our vmin to the absolute 0-value color
    custom_cmap.set_under(orig_cmap(0.0))

    # ==========================================
    # --- 1. Plot Map A (Top Left) ---
    # ==========================================
    ax1 = fig.add_subplot(gs[0, 0], projection=ccrs.Robinson())

    # Panel Label (a)
    ax1.text(0.0, 1.05, "(a)", transform=ax1.transAxes, fontsize=14, fontweight='bold', va='bottom', ha='left')

    im1 = ax1.pcolormesh(map_A.lon, map_A.lat, map_A, transform=ccrs.PlateCarree(),
                         cmap=custom_cmap, vmin=0.1, vmax=vmax, shading='auto')

    ax1.add_feature(cfeature.OCEAN, zorder=2, facecolor='white', edgecolor='k')
    ax1.coastlines(linewidth=0.5, zorder=3)

    if legend_labels is not None:
        ax1.set_title(legend_labels[0], fontsize=14, fontweight='bold')

    plt.colorbar(im1, ax=ax1, orientation='horizontal', pad=0.05, shrink=0.8,
                 label='Cumulative Wet-Bulb Degree-Days (WBDD)', extend='min')

    # ==========================================
    # --- 2. Plot Time Series (Top Right) ---
    # ==========================================
    ax2 = fig.add_subplot(gs[0, 1])

    # Panel Label (b)
    ax2.text(0.0, 1.05, "(b)", transform=ax2.transAxes, fontsize=14, fontweight='bold', va='bottom', ha='left')

    ax2.plot(plot_years, ts_data[name_A], label=name_A, linewidth=2.5, color='#d73027')
    ax2.plot(plot_years, ts_data[name_B], label=name_B, linewidth=2.5, color='#4575b4')
    ax2.fill_between(plot_years, ts_data[name_A], ts_data[name_B],
                     color='gray', alpha=0.2, label='Avoided stress')

    avg_label = "global avg." if land_mask is None else "land avg."
    ax2.set_ylabel(f"Cumulative {avg_label} annual WBDD > {threshold}°C")
    ax2.set_xlabel("Year")

    handles1, labels1 = ax2.get_legend_handles_labels()
    if legend_labels is not None:
        labels1 = legend_labels[:2] + ['Avoided stress'] if len(legend_labels) == 2 else legend_labels[:len(handles1)]

    ax2.grid(linestyle=':', alpha=0.5)
    ax2.set_xlim([plot_years[0], plot_years[-1]])
    ax2.set_ylim(bottom=0)

    ax2_twin = ax2.twinx()

    ax2_twin.plot(plot_years, gmst_data[name_A], label=f"{name_A} (GMST)", linewidth=2.0, linestyle='--', color=cm.actonS(2))
    ax2_twin.plot(plot_years, gmst_data[name_B], label=f"{name_B} (GMST)", linewidth=2.0, linestyle='--', color=cm.naviaS(4))

    ax2_twin.set_ylabel("Global Mean Surface Temperature (°C)")
    ax2_twin.set_ylim([0,4])

    handles2, labels2 = ax2_twin.get_legend_handles_labels()
    if legend_labels is not None:
        labels2 = [f"{legend_labels[0]} (GMST)", f"{legend_labels[1]} (GMST)"]

    ax2.legend(handles1, labels1, frameon=False, loc='upper left')
    ax2_twin.legend(handles2, labels2, frameon=False, loc='lower right')

    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    # ==========================================
    # --- 3. Extra Subplot (Bottom Row) ---
    # ==========================================
    ax3 = fig.add_subplot(gs[1, :])

    # Panel Label (c)
    ax3.text(0.0, 1.05, "(c)", transform=ax3.transAxes, fontsize=14, fontweight='bold', va='bottom', ha='left')

    map_B = map_B_raw * scale_factor

    ar6_land = regionmask.defined_regions.ar6.land
    mask = ar6_land.mask(map_A)
    if land_mask is not None:
        mask = mask.where(land_mask)

    weights = np.cos(np.deg2rad(map_A.lat))
    weights_2d = weights.broadcast_like(map_A)

    reg_means_A = []
    reg_means_B = []
    reg_abbrevs = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)

        for num in ar6_land.numbers:
            region_mask = (mask == num)

            if not region_mask.any():
                continue

            vals_A = map_A.where(region_mask)
            mean_A = vals_A.weighted(weights_2d).mean(skipna=True).values

            vals_B = map_B.where(region_mask)
            mean_B = vals_B.weighted(weights_2d).mean(skipna=True).values

            if not np.isnan(mean_A) and not np.isnan(mean_B):
                reg_means_A.append(float(mean_A))
                reg_means_B.append(float(mean_B))
                reg_abbrevs.append(ar6_land[num].abbrev)

    sorted_indices = np.argsort(reg_means_A)[::-1]

    top_indices = sorted_indices[:top_n_regions]
    top_A = np.array(reg_means_A)[top_indices]
    top_B = np.array(reg_means_B)[top_indices]
    top_abbrevs = np.array(reg_abbrevs)[top_indices]

    x = np.arange(len(top_abbrevs))
    width = 0.35

    bars_A = ax3.bar(x - width/2, top_A, width, label=name_A, color='#d73027', edgecolor='k', linewidth=0.5)
    bars_B = ax3.bar(x + width/2, top_B, width, label=name_B, color='#4575b4', edgecolor='k', linewidth=0.5)

    ax3.bar_label(bars_A, padding=3, fmt='%.0f', fontsize=6, color='#d73027')
    ax3.bar_label(bars_B, padding=3, fmt='%.0f', fontsize=6, color='#4575b4')

    ax3.set_ylabel(f"Regional cumulative WBDD > {threshold}°C")
    ax3.set_xticks(x)
    ax3.set_xticklabels(top_abbrevs, rotation=45, ha='right')

    if legend_labels is not None:
        handles, _ = ax3.get_legend_handles_labels()
        ax3.legend(handles=handles, labels=legend_labels[:2], frameon=False,
                   loc='upper left', bbox_to_anchor=(0.1, 1.0))
    else:
        ax3.legend(frameon=False, loc='upper left', bbox_to_anchor=(0.05, 1.0))

    ax3.grid(axis='y', linestyle=':', alpha=0.5)
    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)

    # --- Inset Map ---
    ax_inset = ax3.inset_axes([0.60, 0.25, 0.40, 0.75], projection=ccrs.PlateCarree())

    ax_inset.add_feature(cfeature.OCEAN, facecolor='lightblue', zorder=1)
    ax_inset.add_feature(cfeature.LAND, facecolor='gray', zorder=1)

    ax_inset.add_geometries(ar6_land.polygons, crs=ccrs.PlateCarree(),
                            facecolor='white', edgecolor='none', zorder=2, alpha=0.7)

    ar6_land.plot(ax=ax_inset, label='abbrev',
                  line_kws={'linewidth': 0.5, 'color': 'black', 'zorder': 4},
                  text_kws={'fontsize': 5, 'zorder': 5, 'fontweight': 'bold',
                            'color': 'black', 'path_effects': [pe.Normal()],
                            'bbox': dict(facecolor='none', edgecolor='none', pad=0)})

    ax_inset.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())
    ax_inset.set_title('')

    if save_path:
        fig.savefig(save_path, bbox_inches='tight', dpi=300)

    return

def plot_regional_wet_bulb_distribution(
    ds: xr.Dataset,
    scenario_names: list[str],
    s_names_short: list[str],
    land_mask: xr.DataArray | None,
    save_path: str | None = None,
    region_specs: dict[str, dict] | None = None,
    colors: dict[str, str] | None = None,
    legend_loc: str | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """
    Plots violin plots of wet bulb temperature distributions for IPCC AR6
    regions (default: SAS, NAU, and SEA). Includes a localized inset map for each.

    Parameters:
    -----------
    ds : xr.Dataset
        Master seasonal dataset with dims (scenario, month, member, lat, lon),
        as produced by utils.generate_seasonal_data.
    region_specs : dict, optional
        Maps region abbreviations to {'title': str, 'months': list[int]} and
        an optional 'inset' position [x0, y0, width, height] in axes fraction;
        replaces the default regions and seasons.
    colors : dict, optional
        Maps each scenario name to a color. Default: the six preprint-scenario
        colors, assigned in the order of `scenario_names`.
    legend_loc : str, optional
        Matplotlib location of a scenario color legend in panel (a).
        Default: no legend.
    """
    if colors is None:
        colors = dict(zip(scenario_names, ['#800000', '#fc7b03', '#d3a640', '#098740', '#0080d0', '#100060']))

    # 1. Define Regions and Seasons
    ar6_land = regionmask.defined_regions.ar6.land

    # Define the regions, titles, and the months to analyze
    # Adjust the months array to whichever season represents peak stress for that region
    if region_specs is None:
        region_specs = {
            'SAS': {'title': 'South Asia (SAS)', 'months': [6, 7, 8]},
            'NAU': {'title': 'Northern Australia (NAU)', 'months': [12, 1, 2]},
            'SEA': {'title': 'Southeast Asia (SEA)', 'months': [6, 7, 8]}
        }
    regions_to_plot = list(region_specs)

    # 2. Generate Master AR6 Mask
    master_ar6_mask = ar6_land.mask(ds)

    # 3. Data Extraction Helper
    def extract_ar6_data(ds_scn, region_abbrev, months):
        """
        Masks data by AR6 region and land mask, filters by months,
        computes spatial weighted mean, returns flattened array.
        """
        # Get integer index for the region (e.g., SAS = 15)
        reg_idx = ar6_land.map_keys(region_abbrev)

        # A. Apply AR6 Region Mask
        subset = ds_scn.where(master_ar6_mask == reg_idx)

        # B. Apply Land Mask (> 0.5 threshold)
        if land_mask is not None:
            subset = subset.where(land_mask > 0.5)

        # C. Filter for Season
        if 'month' in subset.coords:
            subset = subset.where(subset['month'].isin(months), drop=True)
        else:
            # Fallback if your dataset uses a datetime 'time' coordinate instead
            subset = subset.sel(time=subset['time.dt.month'].isin(months))

        # D. Calculate Spatial Weights
        weights = np.cos(np.deg2rad(subset.lat))
        weights.name = "weights"

        # E. Compute Weighted Spatial Average
        regional_avg = subset['wet_bulb'].weighted(weights).mean(dim=["lat", "lon"])

        return regional_avg.values.flatten()

    # 4. Process Data
    plot_data = {reg: [] for reg in regions_to_plot}

    for scn in scenario_names:
        ds_scn = ds.sel(scenario=scn)
        for reg in regions_to_plot:
            vals = extract_ar6_data(ds_scn, reg, region_specs[reg]['months'])
            # Drop any NaNs that might have survived the flatten
            vals = vals[~np.isnan(vals)]
            plot_data[reg].append(vals)

    # 5. Plotting
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)

    for i, (ax, reg_abbrev) in enumerate(zip(axes, regions_to_plot)):
        data = plot_data[reg_abbrev]
        title = region_specs[reg_abbrev]['title']

        # --- Main Violin Plot ---
        parts = ax.violinplot(data, showmeans=False, showmedians=True, showextrema=False)

        for j, pc in enumerate(parts['bodies']):
            pc.set_facecolor(colors[scenario_names[j]])
            pc.set_edgecolor('black')
            pc.set_alpha(0.7)

        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xticks(np.arange(1, len(scenario_names) + 1))
        ax.set_xticklabels(s_names_short, rotation=45, ha='right')
        ax.grid(axis='y', linestyle='--', alpha=0.5)

        means = [np.mean(d) for d in data]
        ax.scatter(np.arange(1, len(data) + 1), means, color='white', edgecolor='black', zorder=10, label='Mean')

        # Panel Label (a)/(b)/(c)
        ax.text(0.0, 1.01, f"({chr(97 + i)})", transform=ax.transAxes, fontsize=16, fontweight='bold', va='bottom', ha='left')

        if i == 0:
            ax.set_ylabel("Regional mean wet-bulb temp. (°C)", fontsize=12)

        # --- Inset Map ---
        # Position: [x0, y0, width, height] in axes fraction coordinates
        inset_pos = region_specs[reg_abbrev].get('inset', [0.03, 0.03, 0.25, 0.25])
        ax_inset = ax.inset_axes(inset_pos, projection=ccrs.PlateCarree())

        # Base styling
        ax_inset.add_feature(cfeature.LAND, facecolor='lightgray', zorder=1)
        ax_inset.add_feature(cfeature.OCEAN, facecolor='white', zorder=1)
        ax_inset.coastlines(linewidth=0.5, zorder=2)

        # Highlight the specific AR6 region
        reg_idx = ar6_land.map_keys(reg_abbrev)
        polygon = ar6_land.polygons[reg_idx]

        ax_inset.add_geometries([polygon], crs=ccrs.PlateCarree(),
                                facecolor='#d73027', edgecolor='black', alpha=0.6, zorder=3)

        # Zoom the map dynamically to the region's bounding box + some padding
        min_lon, min_lat, max_lon, max_lat = ar6_land[reg_idx].bounds
        pad = 15 # degrees of padding around the region
        ax_inset.set_extent([min_lon - pad, max_lon + pad, min_lat - pad, max_lat + pad], crs=ccrs.PlateCarree())

        # Optional: Add a subtle border to the inset so it pops against the gridlines
        for spine in ax_inset.spines.values():
            spine.set_edgecolor('black')
            spine.set_linewidth(0.5)

    if legend_loc is not None:
        handles = [mpatches.Patch(facecolor=colors[s], edgecolor='black', alpha=0.7, label=lab)
                   for s, lab in zip(scenario_names, s_names_short)]
        axes[0].legend(handles=handles, loc=legend_loc, ncol=2, fontsize=11,
                       title='CMIP7 scenario', title_fontsize=11, framealpha=0.9)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches='tight', dpi=300)

    return fig, axes

# ============================================================
# Part D: Emulating CMIP7 Fire Weather / Vapor Pressure Deficit
# ============================================================

def plot_conus_grid(
    ds: xr.Dataset,
    scenario_names: list[str],
    save_path: str | None = None,
    col_titles: list[str] | None = None,
) -> None:
    """
    Plots a 2x4 grid of VPD over CONUS.

    Parameters:
    -----------
    ds : xr.Dataset
        VPD grid dataset with dims (year, season, scenario, lat, lon) and
        variable 'vpd', as produced by utils.generate_fire_weather_grid.
    col_titles : list[str], optional
        Titles of the four columns (scenario A JJA, B JJA, A SON, B SON).
    """

    years = ds.year.values.tolist()
    name_A, name_B = scenario_names

    # --- Configuration ---
    fig = plt.figure(figsize=(22, 6), layout='constrained')

    conus_extent = [-125, -66, 24, 50]
    proj = ccrs.LambertConformal(central_longitude=-96, central_latitude=39)

    cbar_label = "Vapor Pressure Deficit (kPa)"
    hard_cap = 8.0
    cmap_name = 'inferno'

    # Determine Color Scale (Robust Max across all panels)
    all_vals = ds['vpd'].values

    # 99.5th percentile to handle outliers
    vmax = np.nanpercentile(all_vals, 99.5)
    if vmax > hard_cap: vmax = hard_cap

    if col_titles is None:
        col_titles = [
            "High (JJA)", "VLHO (JJA)",
            "High (SON)", "VLHO (SON)"
        ]

    # --- Plotting Loop ---
    plot_idx = 1
    im = None

    for year in years:
        # Construct list of data arrays for this row
        maps = [
            ds['vpd'].sel(year=year, season='JJA', scenario=name_A),
            ds['vpd'].sel(year=year, season='JJA', scenario=name_B),
            ds['vpd'].sel(year=year, season='SON', scenario=name_A),
            ds['vpd'].sel(year=year, season='SON', scenario=name_B)
        ]

        for col_idx, data in enumerate(maps):

            ax = fig.add_subplot(2, 4, plot_idx, projection=proj)
            ax.set_extent(conus_extent, crs=ccrs.PlateCarree())

            # Plot Data with dynamic colormap
            im = ax.pcolormesh(data.lon, data.lat, data, transform=ccrs.PlateCarree(),
                               cmap=cmap_name, vmin=0, vmax=vmax, shading='auto')

            # Mask Ocean (Zorder trick)
            ax.add_feature(cfeature.OCEAN, facecolor='white', edgecolor='none', zorder=10)
            ax.add_feature(cfeature.LAKES, facecolor='white', edgecolor='black', linewidth=0.3, zorder=10)

            # Features
            ax.add_feature(cfeature.BORDERS, linewidth=0.5, zorder=11)
            ax.add_feature(cfeature.STATES, linewidth=0.3, edgecolor='gray', zorder=11)
            ax.add_feature(cfeature.COASTLINE, linewidth=0.6, zorder=12)

            # Titles & Labels
            if col_idx == 0:
                ax.text(-0.05, 0.5, str(year), va='center', ha='right',
                        transform=ax.transAxes, fontsize=18, fontweight='bold', rotation='vertical')

            if year == years[0]:
                ax.set_title(col_titles[col_idx], fontsize=18, fontweight='bold', fontstyle='italic')

            plot_idx += 1

    # --- Shared Colorbar ---
    cbar = fig.colorbar(im, ax=fig.axes, orientation='vertical', fraction=0.02, pad=0.02, aspect=30)
    cbar.set_label(cbar_label, fontsize=16)
    cbar.ax.tick_params(labelsize=14)

    if save_path:
        fig.savefig(save_path, bbox_inches='tight', dpi=300)

def plot_regional_fire_comparison(
    ds: xr.Dataset,
    save_path: str | None = None,
    spread_label: str = '95% CI',
    legend_loc: str = 'upper left',
    inset_positions: dict[int, list[float]] | None = None,
    inset_anchor: str = 'C',
) -> None:
    """
    Plots a 2x2 grid of VPD with a mean ± 1.96 std band (across realizations)
    across WNA, CNA, ENA, and NCA. `spread_label` sets the legend entry of the band
    and `legend_loc` its position in panel (a). Shared axes ensure consistent
    scaling. By default, insets are placed in the 'central corner' of the 2x2
    grid to draw the eye inward; `inset_positions` maps panel index to
    [x0, y0, width, height] in axes coordinates to override this.
    `inset_anchor` aligns each map inside its box (e.g. 'NW' for top left).

    Parameters:
    -----------
    ds : xr.Dataset
        Regional VPD time series dataset with dims (year, region) and variables
        'vpd_realization_mean', 'vpd_realization_std', 'vpd_pattern_mean', as
        produced by utils.generate_regional_vpd_timeseries.
    """

    years = ds.year.values
    regions = ['WNA', 'CNA', 'ENA', 'NCA']
    titles = [
        'Western North America (WNA)',
        'Central North America (CNA)',
        'Eastern North America (ENA)',
        'Northern Central America (NCA)'
    ]

    c_vpd = '#8e44ad'  # Wisteria Purple
    ar6_land = regionmask.defined_regions.ar6.land

    # --- 1. Pre-Calculate Shared Limits ---
    max_vpd = 0

    for reg in regions:
        v_mean = ds['vpd_realization_mean'].sel(region=reg).values
        v_std = ds['vpd_realization_std'].sel(region=reg).values
        current_max_v = np.nanmax(v_mean + 1.96 * v_std)
        if current_max_v > max_vpd:
            max_vpd = current_max_v

    # Set Limits with 10% headroom
    ylim_vpd = [0, max_vpd * 1.1]

    # --- 2. Setup Plot ---
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), sharex=True, sharey=True)
    axes_flat = axes.flatten()

    # Define inset positions: [x0, y0, width, height]
    # Pointing toward the center of the 2x2 grid
    if inset_positions is None:
        inset_positions = {
            0: [0.65, 0.05, 0.32, 0.32],  # Top-Left plot (WNA): Bottom-Right inset
            1: [-0.02, 0.05, 0.32, 0.32],  # Top-Right plot (CNA): Bottom-Left inset
            2: [0.65, 0.65, 0.32, 0.32],  # Bottom-Left plot (ENA): Top-Right inset
            3: [0.03, 0.65, 0.32, 0.32]   # Bottom-Right plot (NCA): Top-Left inset
        }

    # --- 3. Plotting Loop ---
    for i, (ax, reg, title) in enumerate(zip(axes_flat, regions, titles)):

        # Extract Data
        mean_v = ds['vpd_realization_mean'].sel(region=reg).values
        std_v = ds['vpd_realization_std'].sel(region=reg).values
        upper_v = mean_v + 1.96 * std_v
        lower_v = mean_v - 1.96 * std_v

        # Plot Mean Line and Shading
        l1, = ax.plot(years, mean_v, color=c_vpd, linewidth=3, label='VPD (Mean)')
        ci_patch = ax.fill_between(years, lower_v, upper_v, color=c_vpd, alpha=0.2, label=spread_label)

        # Aesthetics & Grid
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_ylim(ylim_vpd)
        ax.set_xlim([years[0], years[-1]])
        ax.grid(True, linestyle=':', alpha=0.6)

        # Panel Label (a)-(d)
        ax.text(0.0, 1.01, f"({chr(97 + i)})", transform=ax.transAxes, fontsize=16, fontweight='bold', va='bottom', ha='left')

        # Outer Labels
        if i % 2 == 0: # Left column (index 0, 2)
            ax.set_ylabel('Vapor Pressure Deficit (kPa)', fontsize=12, fontweight='bold')
        if i >= 2:     # Bottom row (index 2, 3)
            ax.set_xlabel('Year', fontsize=12)

        # Legend (Only on Top Left panel)
        # Default upper left avoids the default bottom-right inset for WNA
        if i == 0:
            ax.legend(loc=legend_loc, frameon=False, fontsize=14)

        # --- 4. Centralized Inset Map ---
        ax_inset = ax.inset_axes(inset_positions[i], projection=ccrs.PlateCarree())
        # Map aspect is fixed, so the anchor sets where the map sits in its box
        ax_inset.set_anchor(inset_anchor)

        ax_inset.add_feature(cfeature.LAND, facecolor='lightgray', zorder=1)
        ax_inset.add_feature(cfeature.OCEAN, facecolor='white', zorder=1)
        ax_inset.coastlines(linewidth=0.5, zorder=2)

        # Highlight the region
        reg_idx = ar6_land.map_keys(reg)
        polygon = ar6_land.polygons[reg_idx]

        ax_inset.add_geometries([polygon], crs=ccrs.PlateCarree(),
                                facecolor=c_vpd, edgecolor='black', alpha=0.6, zorder=3)

        # Zoom to region bounds + padding
        min_lon, min_lat, max_lon, max_lat = ar6_land[reg_idx].bounds
        pad = 12
        ax_inset.set_extent([min_lon - pad, max_lon + pad, min_lat - pad, max_lat + pad], crs=ccrs.PlateCarree())

        # Outline the inset map box
        for spine in ax_inset.spines.values():
            spine.set_edgecolor('black')
            spine.set_linewidth(0.5)

    plt.tight_layout()
    plt.subplots_adjust(wspace=0.05, hspace=0.1)

    if save_path:
        fig.savefig(save_path, bbox_inches='tight', dpi=300)

    return

# ============================================================
# Appendix A: Chronic vs. Acute Wet Bulb Heat Risk
# ============================================================

def plot_chronic_vs_acute_risk(
    wbdd_annual_ds: xr.DataArray,
    std_monthly_ds: xr.Dataset,
    save_path: str = None,
    wbdd_scale: float = 5.0,
    land_mask: xr.DataArray | None = None,
) -> None:
    """
    Creates a scatter plot comparing annual cumulative WBDD > 25°C (chronic
    heat risk) against the local-summer daily wet-bulb temperature standard
    deviation (acute heat risk) for all IPCC AR6 land regions, with an inset
    map of the AR6 regions for reference. The regional WBDD is multiplied by
    `wbdd_scale` (default 1.0 for annual cumulative WBDD maps). If `land_mask`
    (True = land) is given, regional means use land cells only.
    """
    # 1. Fetch all AR6 land regions
    ar6_land = regionmask.defined_regions.ar6.land

    # Pre-calculate masks and weights to save compute time
    mask_2d = ar6_land.mask(wbdd_annual_ds)
    if land_mask is not None:
        mask_2d = mask_2d.where(land_mask)
    weights_2d = np.cos(np.deg2rad(wbdd_annual_ds.lat)).broadcast_like(wbdd_annual_ds)

    x_wbdd = []
    y_std = []
    valid_regions = []
    region_colors = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)

        for num in ar6_land.numbers:
            reg = ar6_land[num]
            reg_abbrev = reg.abbrev

            # --- Dynamically determine NH vs SH Summer ---
            # reg.centroid gives (lon, lat). Index 1 is the latitude.
            centroid_lat = reg.centroid[1]
            if centroid_lat >= 0:
                months = [6, 7, 8]  # Northern Hemisphere (JJA)
                color = '#d73027'   # Red
            else:
                months = [12, 1, 2] # Southern Hemisphere (DJF)
                color = '#4575b4'   # Blue

            # --- X-Axis: Annual Cumulative WBDD ---
            reg_wbdd = wbdd_annual_ds.where(mask_2d == num)
            mean_wbdd = reg_wbdd.weighted(weights_2d).mean(skipna=True).item()

            # --- Y-Axis: Summer Daily Standard Deviation ---
            # (Assuming the variable is 'std')
            summer_std = std_monthly_ds['wbts'].where(std_monthly_ds['month'].isin(months), drop=True).mean(dim='month')
            reg_std = summer_std.where(mask_2d == num)
            mean_std = reg_std.weighted(weights_2d).mean(skipna=True).item()

            # Append if data exists for this region
            if not np.isnan(mean_wbdd) and not np.isnan(mean_std):
                x_wbdd.append(mean_wbdd * wbdd_scale)
                y_std.append(mean_std)
                valid_regions.append(reg_abbrev)
                region_colors.append(color)

    # 3. Calculate Quadrant Thresholds (Medians)
    med_x = np.median(x_wbdd)
    med_y = np.median(y_std)

    # 4. Plotting Setup
    fig, ax = plt.subplots(figsize=(12, 10)) # Made slightly larger to fit all 46 labels

    # Plot the points
    ax.scatter(x_wbdd, y_std, s=120, c=region_colors, edgecolor='black', alpha=0.8, zorder=3)

    # Annotate the Regions
    for i, txt in enumerate(valid_regions):
        ax.annotate(txt, (x_wbdd[i], y_std[i]),
                    xytext=(5, 4), textcoords='offset points',
                    fontsize=8, fontweight='bold', zorder=4)

    # --- Quadrant Labels ---
    bbox_props = dict(boxstyle="round,pad=0.3", fc="white", ec="gray", lw=1, alpha=0.8)

    # Legend for the point colors
    patch_jja = mpatches.Patch(color='#d73027', label='NH Summer (JJA)')
    patch_djf = mpatches.Patch(color='#4575b4', label='SH Summer (DJF)')
    ax.legend(handles=[patch_jja, patch_djf], frameon=False, loc='lower left', ncol=2)

    # Aesthetics
    ax.set_xlabel("Regional cumulative wet-bulb degree-days > 25°C", fontsize=12)
    ax.set_ylabel("Regional mean summer daily wet-bulb temp. standard deviation (°C)", fontsize=12)

    ax.grid(True, linestyle=':', alpha=0.5, zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Box ends at the axes' right edge; the 'NE' anchor puts the fixed-aspect map flush right
    ax_inset = ax.inset_axes([0.30, 0.35, 0.70, 0.636], projection=ccrs.PlateCarree())
    ax_inset.set_anchor('NE')

    # 1. Base Map: Light blue ocean and gray continents (Layer 1)
    ax_inset.add_feature(cfeature.OCEAN, facecolor='lightblue', zorder=1)
    ax_inset.add_feature(cfeature.LAND, facecolor='gray', zorder=1) # Change to 'lightgray' if preferred

    # 2. Opaque White Regions: Fill the AR6 polygons with white over the continents (Layer 2)
    ax_inset.add_geometries(ar6_land.polygons, crs=ccrs.PlateCarree(),
                            facecolor='white', edgecolor='none', zorder=2, alpha=0.7)

    # 3. Coastlines (Layer 3)

    # 4. Outlines and Labels: Pure black text forced by pe.Normal() (Layers 4 & 5)
    ar6_land.plot(ax=ax_inset, label='abbrev',
                  line_kws={'linewidth': 0.5, 'color': 'black', 'zorder': 4},
                  text_kws={'fontsize': 5, 'zorder': 5, 'fontweight': 'bold',
                            'color': 'black', 'path_effects': [pe.Normal()],
                            'bbox': dict(facecolor='none', edgecolor='none', pad=0)})

    ax_inset.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())
    ax_inset.set_title('')

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches='tight', dpi=300)

    return None
