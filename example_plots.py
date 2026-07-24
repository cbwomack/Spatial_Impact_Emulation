# ============================================================
# Author: Christopher B. Womack
# Coding assistance provided by Claude Sonnet 5 and Gemini 3.1 Pro.
# Responsibility for the final manuscript/code lies entirely with the authors.
# GAI tools are not listed as authors and do not bear responsibility for the
# final outcomes.
# ============================================================

# default
import numpy as np

# matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# cartopy
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# Scientific color maps
## https://www.fabiocrameri.ch/colourmaps/
from cmcrameri import cm


def plot_EPPA_MITEarthSampler_test(f, f_emis_ensemble, f_temp_ensemble, save=False, save_path=None):
  fig, ax1 = plt.subplots(figsize=(8,6), constrained_layout=True)
  ax2 = ax1.twinx()
  temp_color = cm.lajollaS(2)
  emis_color = cm.osloS(2)

  emis_med = np.median(f_emis_ensemble, axis=1)
  temp_med = np.median(f_temp_ensemble, axis=1)

  emis_lower = np.percentile(f_emis_ensemble, 2.5, axis=1)
  emis_upper = np.percentile(f_emis_ensemble, 97.5, axis=1)

  temp_lower = np.percentile(f_temp_ensemble, 2.5, axis=1)
  temp_upper = np.percentile(f_temp_ensemble, 97.5, axis=1)

  ax1.fill_between(f.timebounds[1:], emis_lower, emis_upper, color=emis_color, alpha=0.5, label='95% Confidence Interval')
  ax1.plot(f.timebounds[1:], emis_med, c=emis_color, alpha=1)
  ax1.grid(linestyle='--', alpha=0.3, zorder=0)
  ax2.fill_between(f.timebounds, temp_lower, temp_upper, color=temp_color, alpha=0.5, label='95% CI')
  ax2.plot(f.timebounds, temp_med, c=temp_color, alpha=1)

  ax1.tick_params(axis='y', labelcolor=emis_color)
  ax2.tick_params(axis='y', labelcolor=temp_color)

  ax1.set_xlim([2000, 2100])
  ax1.set_ylim([15,105])
  ax1.set_xlabel('Year', fontsize=14)
  ax1.set_ylabel(r'Emissions [Gt CO$_{2,\text{equiv}}$]', color=emis_color, fontsize=14)
  ax1.legend(fontsize=14, loc='upper left')
  ax2.set_ylabel(r'Temperature anomaly [$^\circ$C]', color=temp_color, fontsize=14)
  ax2.set_ylim([0.5,4])

  ax1.set_title(r'Paris-forever ensemble CO$_2$ and GMST',fontsize=16)

  if save:
    plt.savefig(f'{save_path}/PF_test.pdf')

def plot_example_CONUS(ds, year, save=False, save_path=None):

  def get_field(ds, month_idx, percentile_val):
    subset = ds['tas'].sel(
        year=year,
        month=month_idx, 
        forcing=percentile_val
    )
    return subset.mean(dim='member')

  # 1. PREPARE THE DATA
  # -------------------
  conus_extent = [-125, -66, 24, 50]

  # --- Row 1: July (Month 7) ---
  jul_p05 = get_field(ds, 7, 5)
  jul_p95 = get_field(ds, 7, 95)
  jul_diff = jul_p95 - jul_p05

  # --- Row 2: January (Month 1) ---
  jan_p05 = get_field(ds, 1, 5)
  jan_p95 = get_field(ds, 1, 95)
  jan_diff = jan_p95 - jan_p05

  # 2. CALCULATE GLOBAL LIMITS (For Shared Colorbars)
  # -------------------------------------------------
  # Global min/max across ALL 4 absolute plots (Jan/Jul, Best/Worst)
  # This is necessary if they all share ONE colorbar.
  all_abs_data = [jul_p05, jul_p95, jan_p05, jan_p95]
  global_vmin = -40#min([d.min() for d in all_abs_data])
  global_vmax = 40#max([d.max() for d in all_abs_data])

  # Global limit for the 2 difference plots
  all_diff_data = [jul_diff, jan_diff]
  diff_limit = max([max(abs(d.min()), abs(d.max())) for d in all_diff_data])

  # 3. PLOTTING
  # -----------
  # Updated to Robinson Projection
  projection = ccrs.Robinson(central_longitude=-96)
  data_transform = ccrs.PlateCarree()

  fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(12, 5), 
                          subplot_kw={'projection': projection})

  # Titles
  titles = [
      [f"July {year}: Best Case (5th %)", f"July {year}: Worst Case (95th %)", "July Diff"],
      [f"Jan {year}: Best Case (5th %)",  f"Jan {year}: Worst Case (95th %)",  "Jan Diff"]
  ]

  # --- PLOTTING ABSOLUTE VALUES (Cols 0 & 1) ---
  # We store the plot object 'p_abs' to use for the colorbar later
  p_abs = None 
  for row in [0, 1]:
      # Col 0 (Best Case)
      axes[row, 0].pcolormesh(jan_p05.lon, jan_p05.lat, 
                              jan_p05 if row==1 else jul_p05,
                              transform=data_transform,
                              vmin=global_vmin, vmax=-global_vmin, cmap='RdBu_r')
      
      # Col 1 (Worst Case)
      # We assign this to p_abs since it shares the same norms
      p_abs = axes[row, 1].pcolormesh(jan_p95.lon, jan_p95.lat, 
                                      jan_p95 if row==1 else jul_p95,
                                      transform=data_transform,
                                      vmin=global_vmin, vmax=-global_vmin, cmap='RdBu_r')

  # --- PLOTTING DIFFERENCES (Col 2) ---
  p_diff = None
  for row in [0, 1]:
      p_diff = axes[row, 2].pcolormesh(jan_diff.lon, jan_diff.lat, 
                                      jan_diff if row==1 else jul_diff,
                                      transform=data_transform,
                                      vmin=-diff_limit, vmax=diff_limit, cmap='coolwarm')

  # 4. FEATURES & FORMATTING
  # ------------------------
  for i, row in enumerate(axes):
      for j, ax in enumerate(row):
          ax.set_extent(conus_extent)
          ax.add_feature(cfeature.COASTLINE)
          ax.add_feature(cfeature.BORDERS, linestyle=':')
          ax.add_feature(cfeature.STATES, linewidth=0.5, edgecolor='gray')
          ax.set_title(titles[i][j], fontsize=12)

  # 5. VERTICAL COLORBARS
  # ---------------------
  # Adjust layout to make room on the right
  plt.subplots_adjust(wspace=0.05, hspace=0.1, right=0.85, left=0.05, bottom=0.05, top=0.9)

  for i in [0,1]:
      ax_move = axes[i,2]
      pos = ax_move.get_position()
      ax_move.set_position([pos.x0 + 0.075, pos.y0, pos.width, pos.height])

  # Colorbar 1: For the Absolute values (First 4 plots)
  # Position: [left, bottom, width, height] relative to figure
  cbar_ax1 = fig.add_axes([0.59, 0.07, 0.015, 0.8075]) 
  cb1 = plt.colorbar(p_abs, cax=cbar_ax1)
  cb1.set_label('Temperature [°C]')

  # Colorbar 2: For the Difference values (Last 2 plots)
  cbar_ax2 = fig.add_axes([0.935, 0.07, 0.015, 0.8075])
  cb2 = plt.colorbar(p_diff, cax=cbar_ax2)
  cb2.set_label('Difference [°C]')

  if save:
    plt.savefig(f'{save_path}/CONUS_maps.pdf')

def plot_example_CONUS_avg(ds, year, save=False, save_path=None):
  # 1. SETUP DATA
  # -------------
  conus_extent = [-125, -66, 24, 50]

  # City Coordinates (Approximate Center)
  cities = {
      "Boston":   {"coords": (-71.06, 42.36), "color": cm.osloS(2)},
      "Boulder":  {"coords": (-105.27, 40.01), "color": cm.imolaS(1)},
      "Redlands": {"coords": (-117.18, 34.06), "color": cm.actonS(3)}
  }

  # Box Dimensions (Degrees)
  box_w = 4 # Width
  box_h = 2 # Height

  def get_averaged_field(month_idx):
      # Select year 250 (2100), specific month
      subset = ds['tas'].sel(year=year, month=month_idx)
      # Average over BOTH member and forcing dimensions
      return subset.mean(dim=['member', 'forcing'])

  # Get Data
  jul_avg = get_averaged_field(7)
  jan_avg = get_averaged_field(1)

  # 2. PLOTTING SETUP
  # -----------------
  projection = ccrs.Robinson(central_longitude=-96)
  data_transform = ccrs.PlateCarree()

  fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(6, 8), 
                          subplot_kw={'projection': projection})

  # Configuration list for the loop
  plot_configs = [
      {"data": jul_avg, "title": f"Jul. {year} Average", "cmap": "RdBu_r"},
      {"data": jan_avg, "title": f"Jan. {year} Average", "cmap": "RdBu_r"}
  ]

  for i, ax in enumerate(axes):
      config = plot_configs[i]
      
      # A. Plot Data
      # Note: Using robust=True to automatically handle the contrast between Jan/Jul ranges
      ax.pcolormesh(config["data"].lon, config["data"].lat, config["data"], 
                    transform=data_transform, 
                    cmap=config["cmap"])
      
      # B. Add Map Features
      ax.set_extent(conus_extent)
      ax.add_feature(cfeature.COASTLINE)
      ax.add_feature(cfeature.BORDERS, linestyle=':')
      ax.add_feature(cfeature.STATES, linewidth=0.5, edgecolor='gray', alpha=0.5)
      ax.set_title(config["title"], fontsize=14)
      
      # C. Add City Rectangles
      for city_name, props in cities.items():
          lon_center, lat_center = props["coords"]
          
          # Calculate Lower Left Corner for the Rectangle
          lon_corner = lon_center - (box_w / 2)
          lat_corner = lat_center - (box_h / 2)
          
          # Create the patch
          rect = mpatches.Rectangle(
              xy=(lon_corner, lat_corner), 
              width=box_w, 
              height=box_h,
              linewidth=3,
              edgecolor=props["color"],
              facecolor='none',
              transform=data_transform, # Crucial: Transforms the box to match the map projection
              zorder=10 # Ensures it sits on top of borders/data
          )
          
          ax.add_patch(rect)

  plt.tight_layout()
  
  if save:
    plt.savefig(f'{save_path}/CONUS_avg.pdf')


def plot_example_histograms(ds, year, save=False, save_path=None):
  # 1. DEFINE CITIES & BOXES
  # ------------------------
  cities = {
      "Boston, MA":   {"center": (-71.06, 42.36)},
      "Boulder, CO":  {"center": (-105.27, 40.01)},
      "Redlands, CA": {"center": (-117.18, 34.06)}
  }

  # Box dimensions (Degrees)
  box_w = 4
  box_h = 2

  # 2. DATA EXTRACTION HELPER
  # -------------------------
  def get_location_distribution(city_name, month, percentile):
      """
      Returns a 1D array of member values for a specific city/scenario.
      """
      # Calculate bounds
      lon_c, lat_c = cities[city_name]["center"]

      if ds.lon.max() > 180:
          if lon_c < 0:
              lon_c = lon_c + 360

      lon_min, lon_max = lon_c - (box_w/2), lon_c + (box_w/2)
      lat_min, lat_max = lat_c - (box_h/2), lat_c + (box_h/2)
      
      # Select Time & Scenario
      subset = ds['tas'].sel(year=year, month=month, forcing=percentile)
      
      # Spatial Slice
      # Note: 'slice' expects standard coordinate order. 
      # If your lats are 90->-90, you might need slice(lat_max, lat_min).
      # Here we assume standard -90->90 and -180->180.
      loc_slice = subset.sel(
          lon=slice(lon_min, lon_max), 
          lat=slice(lat_min, lat_max)
      )
      
      # Spatial Average to get one value per member
      return loc_slice.mean(dim=['lat', 'lon'])

  # 3. PLOTTING
  # -----------
  fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(6, 8), sharey=True, sharex=True)

  # Define Styles for the 4 Distributions
  styles = [
      # Label, Month, Percentile, Color, Hatch/Style
      ("Jan (Best Case)",  1, 5,  "skyblue",     None),
      ("Jan (Worst Case)", 1, 95, "navy",        None),
      ("Jul (Best Case)",  7, 5,  "gold",        None),
      ("Jul (Worst Case)", 7, 95, "darkred",     None),
  ]

  for i, (city_name, ax) in enumerate(zip(cities.keys(), axes)):
      
      # Loop through the 4 scenarios
      for label, month, pct, color, hatch in styles:
          
          # Get the data (Size = N_members)
          data = get_location_distribution(city_name, month, pct)
          
          # Plot Histogram
          # alpha=0.6 allows us to see overlaps
          # density=True normalizes it so we compare shapes, not just counts
          ax.hist(data, bins=15, alpha=0.5, color=color, 
                  label=label, density=True, edgecolor=color)
          
          # Optional: Add a KDE line (smooth curve) or mean line if it gets too messy
          ax.axvline(data.mean(), color=color, linestyle='--', linewidth=1, alpha=0.8)

          ax.text(
              0.02, 0.95, f'{city_name}', transform=ax.transAxes,
              ha="left", va="top", fontsize=10,
              bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", alpha=0.9)
            )

      if i == 2:
          ax.legend(loc='lower left')
          ax.set_xlabel("Temperature [°C]", fontsize=14)
      
      # Add grid for readability
      ax.grid(axis='y', linestyle=':', alpha=0.3)
      fig.supylabel("Probability Density")

  plt.tight_layout()
  
  if save:
    plt.savefig(f'{save_path}/pdfs.pdf')

def plot_example_wet_bulb(ds, year, save=False, save_path=None):
  # 1. PREPARE DATA
  # ---------------
  # 95th Percentile
  subset = ds['wet_bulb'].sel(year=year, forcing=95, month=7)

  # Average over all members
  data_to_plot = subset.mean(dim='member')

  # 2. PLOT SETUP
  # -------------
  # Use a global Robinson projection
  fig, ax = plt.subplots(figsize=(12, 6), subplot_kw={'projection': ccrs.Robinson()})

  # Set background to gray so NaNs stand out
  ax.set_facecolor("lightgray")

  # 3. PLOT THE MAP
  # ---------------
  # Using 'magma' because it's good for "intensity" (Black -> Purple -> Orange -> Yellow)
  # We set vmin/vmax to capture the critical range (e.g., 0 to 35C)
  p = ax.pcolormesh(data_to_plot.lon, data_to_plot.lat, data_to_plot,
                    transform=ccrs.PlateCarree(),
                    cmap=cm.lajolla,
                    vmin=0, vmax=35, # Cap at 35C (theoretical human survival limit)
                    shading='auto')

  # 4. ADD FEATURES
  # ---------------
  ax.coastlines(linewidth=0.8)
  ax.add_feature(cfeature.BORDERS, linestyle=':', alpha=0.5)
  ax.gridlines(draw_labels=False, linewidth=0.5, color='gray', alpha=0.3, linestyle='--')

  # 5. ADD MATCHING COLORBAR
  # ------------------------
  # The 'fraction' and 'pad' arguments below are the standard method 
  # to make the colorbar height match the plot height.
  cbar = plt.colorbar(p, ax=ax, orientation='vertical', 
                      fraction=0.025, pad=0.04)

  cbar.set_label('Wet Bulb Temperature [°C]', fontsize=12)
  cbar.ax.tick_params(labelsize=10)

  # 6. TITLES
  # ---------
  ax.set_title(f"Projected Average Wet Bulb Temperature: July {year}", fontsize=14, pad=15)
  plt.tight_layout()

  if save:
    plt.savefig(f'{save_path}/wet_bulb_avg.pdf')

def plot_example_threshold(ds, year, threshold, save=False, save_path=None):
  # 1. SETUP & CONFIGURATION
  # ------------------------
  # India Bounding Box [Lon Min, Lon Max, Lat Min, Lat Max]
  india_extent = [60, 95, 5, 37]

  # Scenarios to compare
  scenarios = [5, 50, 95] # The percentile labels

  # 2. CALCULATION HELPER
  # ---------------------
  def calculate_exceedance_prob(month, percentile_val, threshold):
      """
      Returns a 2D DataArray of probability (0-100%).
      """
      # Select Data: Year 2100 (index 250), specific Month & Percentile
      subset = ds['wet_bulb'].sel(
          year=year, 
          month=month, 
          forcing=percentile_val
      )
      
      # Logic:
      # 1. (subset > threshold) creates a Boolean Mask (True/False)
      # 2. .sum(dim='member') counts the 'True's
      # 3. Divide by total members to get fraction, multiply by 100 for %
      
      count_exceeding = (subset > threshold).sum(dim='member')
      total_members = subset.sizes['member']
      
      probability = (count_exceeding / total_members) * 100.0
      return probability

  # 3. PLOTTING SETUP
  # -----------------
  fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(14, 6), 
                          subplot_kw={'projection': ccrs.PlateCarree()})

  # Prepare the data loops
  # We assume we are looking at July (Month 7) as requested
  titles = ["Best Case (5th %)", "Median Case (50th %)", "Worst Case (95th %)"]

  plot_handles = []

  for i, (ax, scen, title) in enumerate(zip(axes, scenarios, titles)):
      
      # Get Probability Map
      prob_map = calculate_exceedance_prob(7, scen, threshold)
      
      # Plotting
      # using vmin=0, vmax=100 ensures the colorbar is always 0-100%
      p = ax.pcolormesh(prob_map.lon, prob_map.lat, prob_map, 
                        transform=ccrs.PlateCarree(),
                        cmap='Reds', # Red indicates danger/probability
                        vmin=0, vmax=100,
                        shading='auto')
      
      plot_handles.append(p)
      
      # Map Features
      ax.set_extent(india_extent)
      ax.coastlines()
      ax.add_feature(cfeature.BORDERS, linestyle=':')
      # Adding States for India context is helpful
      ax.add_feature(cfeature.STATES, linewidth=0.5, edgecolor='gray', alpha=0.5)
      
      ax.set_title(title, fontsize=12)

  # 4. SHARED COLORBAR
  # ------------------
  # Add a single colorbar at the bottom
  cbar_ax = fig.add_axes([0.05, 0.12, 0.8, 0.03]) # [left, bottom, width, height]
  cb = plt.colorbar(plot_handles[0], cax=cbar_ax, orientation='horizontal')
  cb.set_label(f'Probability of Wet Bulb Temp > {threshold}°C [%]', fontsize=12)

  plt.subplots_adjust(wspace=0.05, hspace=0.1, right=0.85, left=0.05, bottom=0.05, top=0.9)

  if save:
    plt.savefig(f'{save_path}/wet_bulb_ET_{threshold}.pdf')