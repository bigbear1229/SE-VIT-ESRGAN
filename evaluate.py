from pathlib import Path
import numpy as np
import xarray as xr
import torch
import torch.nn.functional as F
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr
from skimage.metrics import structural_similarity as ssim
from scipy.interpolate import griddata
import warnings
import os
import matplotlib.pyplot as plt
from tqdm import tqdm
import cartopy.crs as ccrs
import cartopy.feature as cfeature

warnings.filterwarnings('ignore')


# ============================================================
# 1. Data Loading Functions
# ============================================================

def load_gan_result_daily(gan_dir, year):
    """Load SE-ViT-ESRGAN daily mean results"""
    gan_path = Path(gan_dir) / f'esrgan_128x128_{year}.nc'
    ds = xr.open_dataset(gan_path)
    gan_data = ds['t2m'].values
    times = ds['time'].values
    ds.close()

    T_MIN, T_MAX = -43.0+273.15, 43.0+273.15
    def denorm(x): return x * (T_MAX - T_MIN) + T_MIN
    gan_data = denorm(gan_data)

    gan_data = upsample_to_51x51(gan_data, target_shape=(51, 51))

    return gan_data, times


def load_era5_6h(era5_path):
    """Load ERA5 6-hourly data"""
    ds = xr.open_dataset(era5_path)
    era5_data = ds['t2m'].values
    era5_times = ds['valid_time'].values
    ds.close()
    return era5_data, era5_times


def load_bcsd_monthly(bcsd_path, month):
    """Load SEAS5_BCSD monthly mean data"""
    bcsd_ds = xr.open_dataset(bcsd_path)
    if bcsd_ds.lon.max() > 180:
        ds_bcsd = bcsd_ds.assign_coords(lon=(((bcsd_ds.lon + 180) % 360) - 180))
        ds_bcsd = ds_bcsd.sortby('lon')
    lat_min, lon_min, lat_max, lon_max = 31.6, 121.6, 44.3, 134.3
    region_ds = ds_bcsd.sel(lat=slice(lat_max, lat_min), lon=slice(lon_min, lon_max))
    bcsd_data = region_ds.isel(issue_month=month - 1, lead=0).t2m.mean(dim='ens').values
    bcsd_ds.close()
    return bcsd_data


def load_seas5_6h(seas5_path):
    """Load SEAS5 6-hourly data"""
    ds = xr.open_dataset(seas5_path, decode_timedelta=False)
    seas5_data = ds['t2m'].values
    ref_times = ds['forecast_reference_time'].values

    n_ens, n_ref, n_lead, n_lat, n_lon = seas5_data.shape
    ens_mean = np.mean(seas5_data, axis=0)

    data_6h = []
    times_6h = []

    for r in range(n_ref):
        ref_date = ref_times[r]
        days_in_month = pd.Timestamp(ref_date).days_in_month
        for l in range(1, days_in_month * 4):
            hours_offset = l * 6
            actual_time = ref_date + np.timedelta64(int(hours_offset), 'h')
            data_6h.append(ens_mean[r, l - 1, :, :])
            times_6h.append(actual_time)

    data_6h = np.array(data_6h)
    times_6h = np.array(times_6h)

    sort_idx = np.argsort(times_6h)
    data_6h = data_6h[sort_idx]
    times_6h = times_6h[sort_idx]

    ds.close()
    return data_6h, times_6h


def upsample_to_51x51(data, target_shape=(51, 51)):
    """Upsample data to 51x51 resolution"""
    if len(data.shape) == 3:
        n_time, h, w = data.shape
        data_3d = True
    else:
        h, w = data.shape
        data_3d = False
        data = data[np.newaxis, :, :]
        n_time = 1

    data_tensor = torch.tensor(data, dtype=torch.float32).unsqueeze(1)
    upsampled = F.interpolate(data_tensor, size=target_shape, mode='bilinear', align_corners=True)
    upsampled = upsampled.squeeze(1).numpy()

    if data_3d:
        return upsampled
    else:
        return upsampled[0]


def fill_seas5_missing_with_era5(seas5_data, seas5_times, era5_data, era5_times):
    """Fill missing SEAS5 data with ERA5"""
    era5_first_day_mask = ((pd.to_datetime(era5_times).day == 1) & (pd.to_datetime(era5_times).hour == 0))
    era5_first_day_data = era5_data[era5_first_day_mask]
    era5_first_day_times = era5_times[era5_first_day_mask]

    filled_seas5_data = np.concatenate([seas5_data, era5_first_day_data], axis=0)
    filled_seas5_times = np.concatenate([seas5_times, era5_first_day_times], axis=0)

    sort_idx = np.argsort(filled_seas5_times)
    filled_seas5_data = filled_seas5_data[sort_idx]
    filled_seas5_times = filled_seas5_times[sort_idx]

    return filled_seas5_data, filled_seas5_times


def convert_6h_to_daily_mean(data_6h, times_6h):
    """Convert 6-hourly data to daily mean"""
    times_pd = pd.to_datetime(times_6h)
    dates = times_pd.date
    unique_dates = np.unique(dates)

    daily_data = []
    daily_times = []

    for date in unique_dates:
        day_mask = (dates == date)
        day_mean = np.mean(data_6h[day_mask], axis=0)
        daily_data.append(day_mean)
        day_time = pd.Timestamp(date).replace(hour=12)
        daily_times.append(np.datetime64(day_time))

    return np.array(daily_data), np.array(daily_times)


def convert_daily_to_monthly_mean(daily_data, daily_times):
    """Convert daily mean data to monthly mean"""
    times_pd = pd.to_datetime(daily_times)
    year_months = [f"{t.year}-{t.month:02d}" for t in times_pd]
    unique_months = np.unique(year_months)

    monthly_data = []
    monthly_times = []

    for month_str in unique_months:
        month_mask = np.array([ym == month_str for ym in year_months])
        month_mean = np.mean(daily_data[month_mask], axis=0)
        monthly_data.append(month_mean)
        year, month = map(int, month_str.split('-'))
        month_time = pd.Timestamp(year=year, month=month, day=15, hour=12)
        monthly_times.append(np.datetime64(month_time))

    return np.array(monthly_data), np.array(monthly_times)


def load_seas5_monthly_with_era5_fill(seas5_dir, era5_dir, year):
    """Generate SEAS5 monthly mean data using 128x128 ERA5 data"""
    seas5_path = Path(seas5_dir) / f'seas5_t2m_{year}.nc'
    seas5_6h, seas5_times_6h = load_seas5_6h(seas5_path)
    seas5_6h_upsampled = upsample_to_51x51(seas5_6h)

    # Load 128x128 ERA5 data for all months
    all_era5_6h = []
    all_era5_times_6h = []
    
    for month in range(1, 13):
        era5_month_path = Path(era5_dir) / f'era5-land_t2m_not_nan_{year}{month:02d}.nc'
        era5_month_data, era5_month_times = load_era5_6h(era5_month_path)
        era5_month_data_upsampled = upsample_to_51x51(era5_month_data)
        all_era5_6h.append(era5_month_data_upsampled)
        all_era5_times_6h.append(era5_month_times)
    
    era5_6h = np.concatenate(all_era5_6h, axis=0)
    era5_times_6h = np.concatenate(all_era5_times_6h, axis=0)

    seas5_filled_6h, seas5_filled_times = fill_seas5_missing_with_era5(
        seas5_6h_upsampled, seas5_times_6h, era5_6h, era5_times_6h
    )

    seas5_daily, seas5_daily_times = convert_6h_to_daily_mean(seas5_filled_6h, seas5_filled_times)
    seas5_monthly, seas5_monthly_times = convert_daily_to_monthly_mean(seas5_daily, seas5_daily_times)

    return seas5_monthly, seas5_monthly_times


def load_era5_monthly(era5_dir, year, month):
    """Generate ERA5 monthly mean data"""
    era5_path = Path(era5_dir) / f'era5-land_t2m_not_nan_{year}{month:02d}.nc'
    era5_6h, era5_times_6h = load_era5_6h(era5_path)
    era5_6h = upsample_to_51x51(era5_6h)

    era5_daily, era5_daily_times = convert_6h_to_daily_mean(era5_6h, era5_times_6h)
    era5_monthly, era5_monthly_times = convert_daily_to_monthly_mean(era5_daily, era5_daily_times)

    return era5_monthly, era5_monthly_times


def convert_daily_gan_to_monthly(gan_data, gan_times):
    """Convert daily SE-ViT-ESRGAN data to monthly mean"""
    return convert_daily_to_monthly_mean(gan_data, gan_times)


# ============================================================
# 2. Spatial Evaluation Metric Functions
# ============================================================

def calculate_spatial_correlation(pred, obs, valid_mask):
    """Calculate spatial correlation coefficient"""
    pred_valid = pred[valid_mask]
    obs_valid = obs[valid_mask]

    if len(pred_valid) < 3:
        return np.nan

    corr, _ = pearsonr(pred_valid.flatten(), obs_valid.flatten())
    return corr


def calculate_ssim(pred, obs, valid_mask, data_range=None):
    """Calculate SSIM"""
    pred_filled = pred.copy()
    obs_filled = obs.copy()

    if (~valid_mask).any():
        coords = np.where(valid_mask)
        values_pred = pred[valid_mask]
        values_obs = obs[valid_mask]

        grid_x, grid_y = np.meshgrid(np.arange(pred.shape[1]), np.arange(pred.shape[0]))

        pred_filled = griddata(coords[::-1], values_pred, (grid_x, grid_y), method='nearest')
        obs_filled = griddata(coords[::-1], values_obs, (grid_x, grid_y), method='nearest')

    if data_range is None:
        data_range = max(pred_filled.max() - pred_filled.min(),
                         obs_filled.max() - obs_filled.min())
        if data_range == 0:
            data_range = 1

    min_size = min(pred_filled.shape)
    win_size = min(7, min_size) if min_size >= 7 else min_size
    if win_size % 2 == 0:
        win_size -= 1
    if win_size < 3:
        win_size = 3

    try:
        ssim_value = ssim(pred_filled, obs_filled, data_range=data_range, win_size=win_size)
    except:
        mse = np.mean((pred_filled - obs_filled) ** 2)
        ssim_value = 1 / (1 + mse)

    return ssim_value


def calculate_spatial_metrics(pred, obs, valid_mask):
    """Calculate comprehensive spatial evaluation metrics"""
    spatial_corr = calculate_spatial_correlation(pred, obs, valid_mask)
    ssim_value = calculate_ssim(pred, obs, valid_mask)

    return {'spatial_correlation': spatial_corr, 'ssim': ssim_value}


# ============================================================
# 3. Spatial Distribution Calculation Functions
# ============================================================

def calculate_spatial_rmse_map(data_list, obs_data, valid_mask):
    """Calculate RMSE for each grid point"""
    results = {}

    for name, data in data_list:
        n_time, n_lat, n_lon = data.shape
        rmse_map = np.full((n_lat, n_lon), np.nan)

        for i in range(n_lat):
            for j in range(n_lon):
                if not valid_mask[i, j]:
                    continue

                pred_ts = data[:, i, j]
                obs_ts = obs_data[:, i, j]

                valid_ts = ~(np.isnan(pred_ts) | np.isnan(obs_ts))
                if valid_ts.sum() < 10:
                    continue

                pred_valid = pred_ts[valid_ts]
                obs_valid = obs_ts[valid_ts]

                rmse_map[i, j] = np.sqrt(np.mean((pred_valid - obs_valid) ** 2))

        results[name] = rmse_map

    return results


def calculate_bias_map(data_list, obs_data, valid_mask):
    """Calculate Bias for each grid point"""
    results = {}

    for name, data in data_list:
        n_time, n_lat, n_lon = data.shape
        bias_map = np.full((n_lat, n_lon), np.nan)

        for i in range(n_lat):
            for j in range(n_lon):
                if not valid_mask[i, j]:
                    continue

                pred_ts = data[:, i, j]
                obs_ts = obs_data[:, i, j]

                valid_ts = ~(np.isnan(pred_ts) | np.isnan(obs_ts))
                if valid_ts.sum() < 10:
                    continue

                pred_valid = pred_ts[valid_ts]
                obs_valid = obs_ts[valid_ts]

                bias_map[i, j] = np.mean(pred_valid - obs_valid)

        results[name] = bias_map

    return results


# ============================================================
# 4. Data Collection Functions
# ============================================================

def collect_spatial_data(start_year, end_year, gan_path, seas5_dir, era5_dir, bcsd_path):
    """
    Collect data for spatial distribution
    Aggregate all months into 3D arrays (time, lat, lon)
    """
    all_seas5_data = []
    all_gan_data = []
    all_bcsd_data = []
    all_era5_data = []
    all_months = []

    months_list = []
    for year in range(start_year, end_year + 1):
        for month in range(1, 13):
            months_list.append(f"{year}-{month:02d}")

    print(f"Starting spatial data collection... (Total {len(months_list)} months)")

    for year_month in tqdm(months_list, desc="Collecting data"):
        year = int(year_month.split('-')[0])
        month = int(year_month.split('-')[1])
        target_datetime = np.datetime64(pd.Timestamp(year=year, month=month, day=15, hour=12))

        try:
            # SE-ViT-ESRGAN data
            gan_daily, gan_daily_times = load_gan_result_daily(gan_path, year)
            gan_monthly, gan_monthly_times = convert_daily_gan_to_monthly(gan_daily, gan_daily_times)
            gan_idx = np.where(gan_monthly_times == target_datetime)[0]
            if len(gan_idx) == 0:
                continue
            gan_value = gan_monthly[gan_idx[0]]

            # SEAS5 data
            seas5_monthly, seas5_monthly_times = load_seas5_monthly_with_era5_fill(seas5_dir, era5_dir, year)
            seas5_idx = np.where(seas5_monthly_times == target_datetime)[0]
            if len(seas5_idx) == 0:
                continue
            seas5_value = seas5_monthly[seas5_idx[0]]

            # ERA5 data
            era5_monthly, era5_monthly_times = load_era5_monthly(era5_dir, year, month)
            era5_idx = np.where(era5_monthly_times == target_datetime)[0]
            if len(era5_idx) == 0:
                continue
            era5_value = era5_monthly[era5_idx[0]]

            # BCSD data
            bcsd_value = load_bcsd_monthly(Path(bcsd_path) / f'SEAS5_BCSD_t2m_{year}.nc', month)

            # NaN mask processing
            nan_mask = np.isnan(bcsd_value)
            if nan_mask.all():
                continue

            seas5_value = seas5_value.copy()
            era5_value = era5_value.copy()
            gan_value = gan_value.copy()
            bcsd_value = bcsd_value.copy()

            seas5_value[nan_mask] = np.nan
            era5_value[nan_mask] = np.nan
            gan_value[nan_mask] = np.nan
            bcsd_value[nan_mask] = np.nan

            all_seas5_data.append(seas5_value)
            all_gan_data.append(gan_value)
            all_bcsd_data.append(bcsd_value)
            all_era5_data.append(era5_value)
            all_months.append(year_month)

        except Exception as e:
            print(f"Error ({year_month}): {e}")
            continue

    seas5_3d = np.array(all_seas5_data)
    gan_3d = np.array(all_gan_data)
    bcsd_3d = np.array(all_bcsd_data)
    era5_3d = np.array(all_era5_data)

    print(f"Collection complete: {len(all_months)} months, Shape: {seas5_3d.shape}")

    return seas5_3d, gan_3d, bcsd_3d, era5_3d, all_months


# ============================================================
# 5. Spatial Distribution Visualization Functions
# ============================================================

def create_spatial_maps(seas5_3d, gan_3d, bcsd_3d, era5_3d, valid_mask, save_dir='evaluation_results'):
    """Generate spatial distribution maps for RMSE, Bias, and Temporal Correlation"""
    os.makedirs(save_dir, exist_ok=True)

    data_list = [
        ('SEAS5', seas5_3d),
        ('SE-ViT-ESRGAN', gan_3d),
        ('BCSD', bcsd_3d)
    ]

    # Display order: SEAS5, BCSD, SE-ViT-ESRGAN
    display_order = ['SEAS5', 'BCSD', 'SE-ViT-ESRGAN']

    # RMSE spatial distribution
    print("Calculating RMSE spatial distribution...")
    rmse_maps = calculate_spatial_rmse_map(data_list, era5_3d, valid_mask)

    # Bias spatial distribution
    print("Calculating Bias spatial distribution...")
    bias_maps = calculate_bias_map(data_list, era5_3d, valid_mask)

    # Temporal Correlation spatial distribution
    print("Calculating Temporal Correlation spatial distribution...")
    corr_maps = {}
    for name, data in data_list:
        n_time, n_lat, n_lon = data.shape
        corr_map = np.full((n_lat, n_lon), np.nan)

        for i in range(n_lat):
            for j in range(n_lon):
                if not valid_mask[i, j]:
                    continue

                pred_ts = data[:, i, j]
                obs_ts = era5_3d[:, i, j]

                valid_ts = ~(np.isnan(pred_ts) | np.isnan(obs_ts))
                if valid_ts.sum() < 10:
                    continue

                pred_valid = pred_ts[valid_ts]
                obs_valid = obs_ts[valid_ts]

                corr_map[i, j], _ = pearsonr(pred_valid, obs_valid)

        corr_maps[name] = corr_map

    lat = np.linspace(44.3, 31.6, 51)
    lon = np.linspace(121.6, 134.3, 51)

    # RMSE spatial distribution map (order: SEAS5, BCSD, SE-ViT-ESRGAN)
    print("Plotting RMSE spatial distribution map...")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), subplot_kw={'projection': ccrs.PlateCarree()})

    vmin_rmse = 0
    vmax_rmse = max(np.nanmax(rmse_maps['SEAS5']), np.nanmax(rmse_maps['SE-ViT-ESRGAN']), np.nanmax(rmse_maps['BCSD']))

    for idx, name in enumerate(display_order):
        ax = axes[idx]
        rmse_data = rmse_maps[name]

        ax.set_extent([lon.min(), lon.max(), lat.min(), lat.max()], crs=ccrs.PlateCarree())
        #ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
        #ax.add_feature(cfeature.BORDERS, linewidth=0.5, alpha=0.7)
        #ax.add_feature(cfeature.OCEAN, facecolor='lightblue', alpha=0.3)

        im = ax.contourf(lon, lat, rmse_data, levels=20, cmap='RdYlBu_r',
                         transform=ccrs.PlateCarree(), vmin=vmin_rmse, vmax=vmax_rmse)

        ax.set_title(f'{name} - RMSE (K)', fontsize=13, fontweight='bold')

        gl = ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False, alpha=0.3)
        gl.top_labels = False
        gl.right_labels = False

    #plt.suptitle('Spatial Distribution of RMSE by Model during JJA (2016–2024)', fontsize=15, fontweight='bold', y=1.02)
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    cbar = plt.colorbar(im, cax=cbar_ax, orientation='vertical')
    cbar.set_label('RMSE (K)', fontsize=11)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/spatial_rmse_map.png', dpi=150, bbox_inches='tight')
    plt.show()

    # Bias spatial distribution map (order: SEAS5, BCSD, SE-ViT-ESRGAN)
    print("Plotting Bias spatial distribution map...")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), subplot_kw={'projection': ccrs.PlateCarree()})

    bias_max = max(abs(np.nanmax(bias_maps['SEAS5'])), abs(np.nanmin(bias_maps['SEAS5'])),
                   abs(np.nanmax(bias_maps['SE-ViT-ESRGAN'])), abs(np.nanmin(bias_maps['SE-ViT-ESRGAN'])),
                   abs(np.nanmax(bias_maps['BCSD'])), abs(np.nanmin(bias_maps['BCSD'])))
    bias_lim = max(bias_max, 5)

    for idx, name in enumerate(display_order):
        ax = axes[idx]
        bias_data = bias_maps[name]

        ax.set_extent([lon.min(), lon.max(), lat.min(), lat.max()], crs=ccrs.PlateCarree())
        #ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
        #ax.add_feature(cfeature.BORDERS, linewidth=0.5, alpha=0.7)
        #ax.add_feature(cfeature.OCEAN, facecolor='lightblue', alpha=0.3)

        im = ax.contourf(lon, lat, bias_data, levels=20, cmap='RdBu_r',
                         transform=ccrs.PlateCarree(), vmin=-bias_lim, vmax=bias_lim)

        ax.set_title(f'{name} - Bias (K)', fontsize=13, fontweight='bold')

        gl = ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False, alpha=0.3)
        gl.top_labels = False
        gl.right_labels = False

    #plt.suptitle('Spatial Distribution of Bias by Model during JJA (2016–2024)', fontsize=15, fontweight='bold', y=1.02)
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    cbar = plt.colorbar(im, cax=cbar_ax, orientation='vertical')
    cbar.set_label('Bias (K)', fontsize=11)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/spatial_bias_map.png', dpi=150, bbox_inches='tight')
    plt.show()

    # Temporal Correlation spatial distribution map (order: SEAS5, BCSD, SE-ViT-ESRGAN)
    print("Plotting Temporal Correlation spatial distribution map...")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), subplot_kw={'projection': ccrs.PlateCarree()})

    vmin_corr = max(0.75, np.nanmin([np.nanmin(corr_maps['SEAS5']),
                                     np.nanmin(corr_maps['SE-ViT-ESRGAN']),
                                     np.nanmin(corr_maps['BCSD'])]))
    vmax_corr = 1.0

    for idx, name in enumerate(display_order):
        ax = axes[idx]
        corr_data = corr_maps[name]

        ax.set_extent([lon.min(), lon.max(), lat.min(), lat.max()], crs=ccrs.PlateCarree())
        #ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
        #ax.add_feature(cfeature.BORDERS, linewidth=0.5, alpha=0.7)
        #ax.add_feature(cfeature.OCEAN, facecolor='lightblue', alpha=0.3)

        levels = np.linspace(vmin_corr, vmax_corr, 25)
        im = ax.contourf(lon, lat, corr_data, levels=levels, cmap='RdYlBu_r',
                         transform=ccrs.PlateCarree(), vmin=vmin_corr, vmax=vmax_corr)

        mean_corr = np.nanmean(corr_data)
        ax.set_title(f'{name} - Temporal Correlation\n(Mean: {mean_corr:.3f})',
                     fontsize=13, fontweight='bold')

        gl = ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False, alpha=0.3)
        gl.top_labels = False
        gl.right_labels = False

    #plt.suptitle('Spatial Distribution of Temporal Correlation Coefficient by Model during JJA (2016–2024)',
    #             fontsize=15, fontweight='bold', y=1.02)
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    cbar = plt.colorbar(im, cax=cbar_ax, orientation='vertical')
    cbar.set_label('Temporal Correlation', fontsize=11)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/spatial_temporal_correlation_map.png', dpi=150, bbox_inches='tight')
    plt.show()

    # RMSE improvement rate (SE-ViT-ESRGAN vs BCSD)
    print("Plotting RMSE improvement rate spatial distribution map...")
    fig, ax = plt.subplots(1, 1, figsize=(10, 8), subplot_kw={'projection': ccrs.PlateCarree()})

    improvement = (rmse_maps['BCSD'] - rmse_maps['SE-ViT-ESRGAN']) / rmse_maps['BCSD'] * 100

    ax.set_extent([lon.min(), lon.max(), lat.min(), lat.max()], crs=ccrs.PlateCarree())
    #ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
    #ax.add_feature(cfeature.BORDERS, linewidth=0.5, alpha=0.7)
    #ax.add_feature(cfeature.OCEAN, facecolor='lightblue', alpha=0.3)

    im = ax.contourf(lon, lat, improvement, levels=20, cmap='RdBu_r',
                     transform=ccrs.PlateCarree(), vmin=-30, vmax=30)

    gl = ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False, alpha=0.3)
    gl.top_labels = False
    gl.right_labels = False

    cbar = plt.colorbar(im, ax=ax, orientation='vertical', pad=0.05)
    cbar.set_label('Improvement Rate (%)', fontsize=11)

    #plt.suptitle('RMSE Improvement of SE-ViT-ESRGAN over BCSD\n(Positive Values Indicate SE-ViT-ESRGAN Superiority)',
    #             fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/spatial_rmse_improvement_map.png', dpi=150, bbox_inches='tight')
    plt.show()

    return rmse_maps, bias_maps, corr_maps


# ============================================================
# 6. BCSD vs SE-ViT-ESRGAN Comparison Map Functions
# ============================================================

def plot_bcsd_vs_gan_comparison_maps(seas5_3d, gan_3d, bcsd_3d, era5_3d, valid_mask, save_dir='evaluation_results'):
    """Generate direct BCSD vs SE-ViT-ESRGAN comparison maps"""
    from scipy.stats import pearsonr

    os.makedirs(save_dir, exist_ok=True)

    n_time, n_lat, n_lon = seas5_3d.shape

    gan_rmse = np.full((n_lat, n_lon), np.nan)
    bcsd_rmse = np.full((n_lat, n_lon), np.nan)
    gan_corr = np.full((n_lat, n_lon), np.nan)
    bcsd_corr = np.full((n_lat, n_lon), np.nan)

    print("Calculating BCSD vs SE-ViT-ESRGAN comparison...")
    for i in tqdm(range(n_lat), desc="Grid point calculation"):
        for j in range(n_lon):
            if not valid_mask[i, j]:
                continue

            gan_ts = gan_3d[:, i, j]
            bcsd_ts = bcsd_3d[:, i, j]
            obs_ts = era5_3d[:, i, j]

            valid = ~(np.isnan(gan_ts) | np.isnan(bcsd_ts) | np.isnan(obs_ts))
            if valid.sum() < 10:
                continue

            gan_rmse[i, j] = np.sqrt(np.mean((gan_ts[valid] - obs_ts[valid]) ** 2))
            bcsd_rmse[i, j] = np.sqrt(np.mean((bcsd_ts[valid] - obs_ts[valid]) ** 2))

            gan_corr[i, j], _ = pearsonr(gan_ts[valid], obs_ts[valid])
            bcsd_corr[i, j], _ = pearsonr(bcsd_ts[valid], obs_ts[valid])

    lat = np.linspace(44.3, 31.6, 51)
    lon = np.linspace(121.6, 134.3, 51)

    rmse_diff = bcsd_rmse - gan_rmse
    corr_diff = bcsd_corr - gan_corr

    # Statistical summary
    print("\n" + "=" * 70)
    print("BCSD vs SE-ViT-ESRGAN Grid Point Comparison Statistics")
    print("=" * 70)

    n_valid = np.sum(~np.isnan(rmse_diff))
    n_gan_win_rmse = np.sum((rmse_diff > 0.1) & ~np.isnan(rmse_diff))
    n_bcsd_win_rmse = np.sum((rmse_diff < -0.1) & ~np.isnan(rmse_diff))
    n_tie_rmse = np.sum((np.abs(rmse_diff) <= 0.1) & ~np.isnan(rmse_diff))

    n_gan_win_corr = np.sum((corr_diff < -0.05) & ~np.isnan(corr_diff))
    n_bcsd_win_corr = np.sum((corr_diff > 0.05) & ~np.isnan(corr_diff))
    n_tie_corr = np.sum((np.abs(corr_diff) <= 0.05) & ~np.isnan(corr_diff))

    print(f"\nTotal valid grid points: {n_valid}")
    print(f"\n[RMSE Criterion] (Lower RMSE is better)")
    print(f"  - SE-ViT-ESRGAN superior regions (red): {n_gan_win_rmse} ({n_gan_win_rmse / n_valid * 100:.1f}%)")
    print(f"  - BCSD superior regions (blue): {n_bcsd_win_rmse} ({n_bcsd_win_rmse / n_valid * 100:.1f}%)")
    print(f"  - Similar performance (gray): {n_tie_rmse} ({n_tie_rmse / n_valid * 100:.1f}%)")

    print(f"\n[Temporal Correlation Criterion] (Higher correlation is better)")
    print(f"  - SE-ViT-ESRGAN superior regions (red): {n_gan_win_corr} ({n_gan_win_corr / n_valid * 100:.1f}%)")
    print(f"  - BCSD superior regions (blue): {n_bcsd_win_corr} ({n_bcsd_win_corr / n_valid * 100:.1f}%)")
    print(f"  - Similar performance (gray): {n_tie_corr} ({n_tie_corr / n_valid * 100:.1f}%)")

    print(f"\n[Average Performance]")
    print(f"  SE-ViT-ESRGAN mean RMSE: {np.nanmean(gan_rmse):.3f} K")
    print(f"  BCSD mean RMSE: {np.nanmean(bcsd_rmse):.3f} K")
    print(f"  SE-ViT-ESRGAN mean correlation: {np.nanmean(gan_corr):.3f}")
    print(f"  BCSD mean correlation: {np.nanmean(bcsd_corr):.3f}")
    print("=" * 70)

    return rmse_diff, corr_diff


# ============================================================
# 7. Evaluation Functions
# ============================================================

def evaluate_single_month(year_month, gan_path, seas5_dir, era5_dir, bcsd_path):
    """Calculate performance metrics for a single month"""
    year = int(year_month.split('-')[0])
    month = int(year_month.split('-')[1])
    target_datetime = np.datetime64(pd.Timestamp(year=year, month=month, day=15, hour=12))

    try:
        gan_daily, gan_daily_times = load_gan_result_daily(gan_path, year)
        gan_monthly, gan_monthly_times = convert_daily_gan_to_monthly(gan_daily, gan_daily_times)
        gan_idx = np.where(gan_monthly_times == target_datetime)[0]
        if len(gan_idx) == 0:
            return None
        gan_value = gan_monthly[gan_idx[0]]

        seas5_monthly, seas5_monthly_times = load_seas5_monthly_with_era5_fill(seas5_dir, era5_dir, year)
        seas5_idx = np.where(seas5_monthly_times == target_datetime)[0]
        if len(seas5_idx) == 0:
            return None
        seas5_value = seas5_monthly[seas5_idx[0]]

        era5_monthly, era5_monthly_times = load_era5_monthly(era5_dir, year, month)
        era5_idx = np.where(era5_monthly_times == target_datetime)[0]
        if len(era5_idx) == 0:
            return None
        era5_value = era5_monthly[era5_idx[0]]

        bcsd_value = load_bcsd_monthly(Path(bcsd_path) / f'SEAS5_BCSD_t2m_{year}.nc', month)

        nan_mask = np.isnan(bcsd_value)
        if nan_mask.all():
            return None

        seas5_value = seas5_value.copy()
        era5_value = era5_value.copy()
        gan_value = gan_value.copy()
        bcsd_value = bcsd_value.copy()

        seas5_value[nan_mask] = np.nan
        era5_value[nan_mask] = np.nan
        gan_value[nan_mask] = np.nan
        bcsd_value[nan_mask] = np.nan

        obs_flat = era5_value.flatten()
        raw_flat = seas5_value.flatten()
        gan_flat = gan_value.flatten()
        bcsd_flat = bcsd_value.flatten()
        nan_mask_flat = nan_mask.flatten()

        valid_mask_local = ~nan_mask_flat
        valid_mask_local = valid_mask_local & ~(np.isnan(obs_flat) | np.isnan(raw_flat) |
                                                np.isnan(gan_flat) | np.isnan(bcsd_flat))

        if valid_mask_local.sum() < 10:
            return None

        obs = obs_flat[valid_mask_local]
        raw = raw_flat[valid_mask_local]
        gan = gan_flat[valid_mask_local]
        bcsd = bcsd_flat[valid_mask_local]

        metrics = {
            'year_month': year_month, 'year': year, 'month': month,
            'raw_mae': mean_absolute_error(obs, raw),
            'raw_rmse': np.sqrt(mean_squared_error(obs, raw)),
            'raw_bias': np.mean(raw - obs),
            'raw_r2': r2_score(obs, raw),
            'gan_mae': mean_absolute_error(obs, gan),
            'gan_rmse': np.sqrt(mean_squared_error(obs, gan)),
            'gan_bias': np.mean(gan - obs),
            'gan_r2': r2_score(obs, gan),
            'bcsd_mae': mean_absolute_error(obs, bcsd),
            'bcsd_rmse': np.sqrt(mean_squared_error(obs, bcsd)),
            'bcsd_bias': np.mean(bcsd - obs),
            'bcsd_r2': r2_score(obs, bcsd),
            'n_valid': valid_mask_local.sum()
        }

        spatial_raw = calculate_spatial_metrics(seas5_value, era5_value, ~nan_mask)
        spatial_qdm = calculate_spatial_metrics(gan_value, era5_value, ~nan_mask)
        spatial_bcsd = calculate_spatial_metrics(bcsd_value, era5_value, ~nan_mask)

        metrics.update({
            'raw_spatial_corr': spatial_raw['spatial_correlation'],
            'raw_ssim': spatial_raw['ssim'],
            'gan_spatial_corr': spatial_qdm['spatial_correlation'],
            'gan_ssim': spatial_qdm['ssim'],
            'bcsd_spatial_corr': spatial_bcsd['spatial_correlation'],
            'bcsd_ssim': spatial_bcsd['ssim'],
        })

        return metrics

    except Exception as e:
        print(f"Error occurred ({year_month}): {str(e)}")
        return None


def evaluate_all_months(start_year, end_year, gan_path, seas5_dir, era5_dir, bcsd_path):
    """Perform evaluation for the entire period"""
    all_metrics = []
    months_list = []
    for year in range(start_year, end_year + 1):
        for month in range(1, 13):
            months_list.append(f"{year}-{month:02d}")

    print(f"Starting evaluation of {len(months_list)} months...")
    for year_month in tqdm(months_list, desc="Monthly evaluation progress"):
        metrics = evaluate_single_month(year_month, gan_path, seas5_dir, era5_dir, bcsd_path)
        if metrics is not None:
            all_metrics.append(metrics)

    print(f"Evaluation complete: {len(all_metrics)}/{len(months_list)} months successful")
    return pd.DataFrame(all_metrics)


# ============================================================
# 8. Basic Visualization Functions
# ============================================================

def plot_time_series_metrics(df, save_path='time_series_metrics.png'):
    """Time series performance metric plots (order: SEAS5, BCSD, SE-ViT-ESRGAN)"""
    fig, axes = plt.subplots(4, 1, figsize=(18, 14))

    df_summer = df[df['month'].isin([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])].copy()
    df_summer = df_summer.sort_values(['year', 'month'])
    df_summer['year_month_label'] = df_summer['year'].astype(str) + '-' + df_summer['month'].astype(str).str.zfill(2)
    x_positions = np.arange(len(df_summer))

    # Display order: SEAS5, BCSD, SE-ViT-ESRGAN
    plot_configs = [
        ('raw', 'SEAS5', '#00FFFF', 'o-'),
        ('bcsd', 'BCSD', '#0000FF', '^-'),
        ('gan', 'SE-ViT-ESRGAN', '#FF0000', 's-')
    ]

    metrics_list = [
        ('mae', 'MAE (K)', 'Monthly MAE from January 2016 to December 2024'),
        ('rmse', 'RMSE (K)', 'Monthly RMSE from January 2016 to December 2024'),
        ('bias', 'Bias (K)', 'Monthly Bias from January 2016 to December 2024'),
        ('r2', 'R²', 'Monthly R² from January 2016 to December 2024')
    ]

    for idx, (metric, ylabel, title) in enumerate(metrics_list):
        ax = axes[idx]

        for prefix, label, color, marker in plot_configs:
            ax.plot(x_positions, df_summer[f'{prefix}_{metric}'], marker, color=color,
                    label=label, markersize=6, linewidth=1.5, alpha=0.8)

        if metric == 'bias':
            ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
        if metric == 'r2':
            ax.set_ylim([0, 1])

        ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc='upper left', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xticks(x_positions)
        ax.set_xticklabels(df_summer['year_month_label'], rotation=45, ha='right', fontsize=9)

    axes[3].set_xlabel('Year-Month', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Time series plot saved: {save_path}")
    plt.show()


def plot_spatial_metrics(df, save_path='evaluation_results/spatial_metrics.png'):
    """
    Spatial correlation and SSIM time series plots (order: SEAS5, BCSD, SE-ViT-ESRGAN)
    """
    fig, axes = plt.subplots(2, 1, figsize=(16, 10))

    df_summer = df[df['month'].isin([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])].copy()
    df_summer = df_summer.sort_values(['year', 'month'])
    df_summer['year_month_label'] = df_summer['year'].astype(str) + '-' + df_summer['month'].astype(str).str.zfill(2)
    x_positions = np.arange(len(df_summer))

    # Display order: SEAS5, BCSD, SE-ViT-ESRGAN
    plot_configs = [
        ('raw', 'SEAS5', '#00FFFF', 'o-'),
        ('bcsd', 'BCSD', '#0000FF', '^-'),
        ('gan', 'SE-ViT-ESRGAN', '#FF0000', 's-')
    ]

    # 1. Spatial correlation
    ax = axes[0]
    for prefix, label, color, marker in plot_configs:
        ax.plot(x_positions, df_summer[f'{prefix}_spatial_corr'], marker, color=color,
                label=label, markersize=6, linewidth=1.5, alpha=0.8)
    ax.set_ylabel('PCC', fontsize=12, fontweight='bold')
    ax.set_title('Monthly PCC from January 2016 to December 2024', fontsize=14, fontweight='bold')
    ax.legend(loc='lower left', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0.5, 1])
    ax.set_xticks(x_positions)
    ax.set_xticklabels(df_summer['year_month_label'], rotation=45, ha='right', fontsize=9)

    # 2. SSIM
    ax = axes[1]
    for prefix, label, color, marker in plot_configs:
        ax.plot(x_positions, df_summer[f'{prefix}_ssim'], marker, color=color,
                label=label, markersize=6, linewidth=1.5, alpha=0.8)
    ax.set_ylabel('SSIM', fontsize=12, fontweight='bold')
    ax.set_xlabel('Year-Month', fontsize=12, fontweight='bold')
    ax.set_title('Monthly SSIM from January 2016 to December 2024', fontsize=14, fontweight='bold')
    ax.legend(loc='lower left', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0.5, 1])
    ax.set_xticks(x_positions)
    ax.set_xticklabels(df_summer['year_month_label'], rotation=45, ha='right', fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Spatial metrics plot saved: {save_path}")
    plt.show()


def plot_summary_statistics_basic(df, save_path='evaluation_results/summary_statistics_basic.png'):
    """Basic statistics boxplots: MAE, RMSE, Bias, R² (1 row, 4 columns)"""
    fig, axes = plt.subplots(1, 4, figsize=(16, 6))

    metrics = ['mae', 'rmse', 'bias', 'r2']
    titles = ['MAE', 'RMSE', 'Bias', 'R²']
    ylabels = ['MAE (K)', 'RMSE (K)', 'Bias (K)', 'R²']
    ylims = [None, None, None, (0, 1)]

    colors = ['#00FFFF', '#0000FF', '#FF0000']  # SEAS5, BCSD, SE-ViT-ESRGAN
    labels = ['SEAS5', 'BCSD', 'SE-ViT-ESRGAN']

    for idx, (metric, title, ylabel, ylim) in enumerate(zip(metrics, titles, ylabels, ylims)):
        ax = axes[idx]

        if metric == 'bias':
            data_to_plot = [
                df['raw_bias'].dropna().values,
                df['bcsd_bias'].dropna().values,
                df['gan_bias'].dropna().values
            ]
        else:
            data_to_plot = [
                df[f'raw_{metric}'].dropna().values,
                df[f'bcsd_{metric}'].dropna().values,
                df[f'gan_{metric}'].dropna().values
            ]

        bp = ax.boxplot(data_to_plot, labels=labels, patch_artist=True)

        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=11)
        ax.grid(True, alpha=0.3, axis='y')
        if ylim:
            ax.set_ylim(ylim)

        # Add 0 line for Bias
        if metric == 'bias':
            ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)

        means = [np.mean(data) for data in data_to_plot]
        for i, mean in enumerate(means):
            offset = 0.05 if mean > 0 else -0.15
            va = 'bottom' if mean > 0 else 'top'
            ax.text(i + 1, mean + offset, f'{mean:.3f}', ha='center', va=va,
                    fontsize=8, fontweight='bold')

    #plt.suptitle('Performance Comparison: SEAS5 vs. BCSD vs. SE-ViT-ESRGAN during JJA (2016–2024)',
    #             fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Basic summary statistics plot saved: {save_path}")
    plt.show()


def plot_summary_statistics_spatial(df, save_path='evaluation_results/summary_statistics_spatial.png'):
    """Spatial statistics boxplots: Spatial Correlation, SSIM (1 row, 2 columns)"""
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    metrics = ['spatial_corr', 'ssim']
    titles = ['PCC', 'SSIM']
    ylabels = ['Correlation', 'SSIM']
    ylims = [(0, 1), (0, 1)]

    colors = ['#00FFFF', '#0000FF', '#FF0000']  # SEAS5, BCSD, SE-ViT-ESRGAN
    labels = ['SEAS5', 'BCSD', 'SE-ViT-ESRGAN']

    for idx, (metric, title, ylabel, ylim) in enumerate(zip(metrics, titles, ylabels, ylims)):
        ax = axes[idx]

        data_to_plot = [
            df[f'raw_{metric}'].dropna().values,
            df[f'bcsd_{metric}'].dropna().values,
            df[f'gan_{metric}'].dropna().values
        ]

        bp = ax.boxplot(data_to_plot, labels=labels, patch_artist=True)

        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=11)
        ax.grid(True, alpha=0.3, axis='y')
        if ylim:
            ax.set_ylim(ylim)

        means = [np.mean(data) for data in data_to_plot]
        for i, mean in enumerate(means):
            ax.text(i + 1, mean + 0.02, f'{mean:.3f}', ha='center', va='bottom',
                    fontsize=8, fontweight='bold')

    #plt.suptitle('Spatial Performance Comparison: SEAS5 vs. BCSD vs. SE-ViT-ESRGAN during JJA (2016–2024)',
    #             fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Spatial summary statistics plot saved: {save_path}")
    plt.show()


def print_summary_table(df):
    """Print summary statistics (SCI paper standard: Bias uses original values)"""
    print("\n" + "=" * 100)
    print("Summary of Performance Metrics (2016-2024, JJA)")
    print("=" * 100)

    # Bias uses original values, other metrics as is
    metrics = ['mae', 'rmse', 'r2', 'spatial_corr', 'ssim']
    metric_names = ['MAE (K)', 'RMSE (K)', 'R²', 'Spatial Correlation', 'SSIM']

    print(f"\n{'Metric':<20} {'SEAS5':>12} {'BCSD':>12} {'SE-ViT-ESRGAN':>12} {'vs BCSD':>10} {'vs SEAS5':>10}")
    print("-" * 85)

    # Output MAE, RMSE, R², Spatial Correlation, SSIM
    for metric, name in zip(metrics, metric_names):
        raw_val = df[f'raw_{metric}'].mean()
        gan_val = df[f'gan_{metric}'].mean()
        bcsd_val = df[f'bcsd_{metric}'].mean()

        if metric in ['mae', 'rmse']:
            gan_vs_bcsd = (bcsd_val - gan_val) / bcsd_val * 100 if bcsd_val != 0 else 0
            gan_vs_raw = (raw_val - gan_val) / raw_val * 100 if raw_val != 0 else 0
        else:
            gan_vs_bcsd = (gan_val - bcsd_val) / abs(bcsd_val) * 100 if bcsd_val != 0 else 0
            gan_vs_raw = (gan_val - raw_val) / abs(raw_val) * 100 if raw_val != 0 else 0

        print(f"{name:<20} {raw_val:>12.3f} {bcsd_val:>12.3f} {gan_val:>12.3f} "
              f"{gan_vs_bcsd:>9.1f}% {gan_vs_raw:>9.1f}%")

    # Bias printed separately (original values with sign)
    print("-" * 85)
    raw_bias = df['raw_bias'].mean()
    bcsd_bias = df['bcsd_bias'].mean()
    gan_bias = df['gan_bias'].mean()

    # Improvement rate calculation (Bias closer to 0 is better)
    gan_vs_bcsd = (abs(bcsd_bias) - abs(gan_bias)) / abs(bcsd_bias) * 100 if abs(bcsd_bias) != 0 else 0
    gan_vs_raw = (abs(raw_bias) - abs(gan_bias)) / abs(raw_bias) * 100 if abs(raw_bias) != 0 else 0

    print(f"{'Bias (K)':<20} {raw_bias:>12.3f} {bcsd_bias:>12.3f} {gan_bias:>12.3f} "
          f"{gan_vs_bcsd:>9.1f}% {gan_vs_raw:>9.1f}%")

    print("=" * 100)
    print(f"Total evaluated months: {len(df)}")
    print("\nNote: Positive bias indicates overestimation, negative bias indicates underestimation")


# ============================================================
# 9. Main Execution
# ============================================================

if __name__ == "__main__":
    # Path settings
    ESRGAN_PATH = 'generator_db'
    SEAS5_DIR = 'data/seas5_32x32'
    ERA5_DIR = 'data/era5-land_128x128/'
    BCSD_PATH = 'data/seas5-bcsd/'

    # Create results directory
    os.makedirs('evaluation_results', exist_ok=True)

    # 1. Perform basic evaluation
    print("=" * 60)
    print("1. Starting monthly evaluation (including spatial metrics)...")
    print("=" * 60)
    df_results = evaluate_all_months(
        start_year=2016,
        end_year=2024,
        gan_path=ESRGAN_PATH,
        seas5_dir=SEAS5_DIR,
        era5_dir=ERA5_DIR,
        bcsd_path=BCSD_PATH
    )

    # 2. Save results
    df_results.to_csv('evaluation_results/monthly_metrics_2016_2024.csv', index=False)
    print(f"\nResults saved: evaluation_results/monthly_metrics_2016_2024.csv")

    # 3. Basic visualization
    print("\n" + "=" * 60)
    print("2. Generating basic visualizations...")
    print("=" * 60)
    plot_time_series_metrics(df_results, save_path='evaluation_results/time_series_metrics.png')
    plot_spatial_metrics(df_results, save_path='evaluation_results/spatial_metrics.png')
    plot_summary_statistics_basic(df_results, save_path='evaluation_results/summary_statistics_basic.png')
    plot_summary_statistics_spatial(df_results, save_path='evaluation_results/summary_statistics_spatial.png')
    print_summary_table(df_results)

    # 4. Collect spatial distribution data
    print("\n" + "=" * 60)
    print("3. Collecting spatial distribution data...")
    print("=" * 60)

    seas5_3d, gan_3d, bcsd_3d, era5_3d, all_months = collect_spatial_data(
        start_year=2016,
        end_year=2024,
        gan_path=ESRGAN_PATH,
        seas5_dir=SEAS5_DIR,
        era5_dir=ERA5_DIR,
        bcsd_path=BCSD_PATH
    )

    # Create valid mask
    valid_mask = ~np.isnan(bcsd_3d[0])

    # 5. Generate basic spatial distribution maps
    print("\n" + "=" * 60)
    print("4. Generating spatial distribution maps...")
    print("=" * 60)

    rmse_maps, bias_maps, corr_maps = create_spatial_maps(
        seas5_3d, gan_3d, bcsd_3d, era5_3d, valid_mask,
        save_dir='evaluation_results'
    )

    # 6. Generate BCSD vs SE-ViT-ESRGAN comparison maps
    print("\n" + "=" * 60)
    print("5. Generating BCSD vs SE-ViT-ESRGAN comparison maps...")
    print("=" * 60)

    rmse_diff, corr_diff = plot_bcsd_vs_gan_comparison_maps(
        seas5_3d, gan_3d, bcsd_3d, era5_3d, valid_mask,
        save_dir='evaluation_results'
    )