import glob
import numpy as np

import torch
from torch.utils.data import Dataset, DataLoader
import xarray as xr
from pathlib import Path
import calendar
from functools import lru_cache
from datetime import datetime, date

class SimpleTemperatureNorm:

    def __init__(self, min_temp=-43.0+273.15, max_temp=43.0+273.15):
        self.min_temp = min_temp
        self.max_temp = max_temp

    def __call__(self, x):
        return (x - self.min_temp) / (self.max_temp - self.min_temp)

    def inverse(self, x):
        return x * (self.max_temp - self.min_temp) + self.min_temp


class ClimateSRDataset(Dataset):
    def __init__(self, seas5_dir, era5_dir, years, h_lr,
                 transform=None, target_transform=None):
        self.seas5_dir = Path(seas5_dir)
        self.era5_dir = Path(era5_dir)
        self.years = years
        self.h_lr = h_lr
        self.transform = transform
        self.target_transform = target_transform

        self.seas5_data = {}  # {year: numpy array}
        self.era5_data = {}  # {year: {month: numpy array}}
        self._preload_all_data()
        self.samples = self._build_index()
        self._make_season_map()
        self._make_coordinate_maps()

    def _build_index(self):
        samples = []
        for year in self.years:
            if year not in self.seas5_data:
                continue

            for _month in range(0, 12):
                month = _month % 12 + 1
                # ERA5 데이터가 있는 월만 처리
                if month not in self.era5_data.get(year, {}):
                    continue

                _, days = calendar.monthrange(year, month)
                for day in range(1, days + 1):
                    samples.append({
                        'year': year,
                        'month': month,
                        'day': day
                    })
        return samples

    def _preload_all_data(self):
        """모든 SEAS5와 ERA5 데이터를 RAM에 적재"""
        print("=" * 60)
        print("데이터 RAM 적재 시작...")
        print("=" * 60)

        # ERA5 데이터 로드 (월별)
        for year in self.years:
            self.era5_data[year] = {}
            for _month in range(0, 12):
                month = _month % 12 + 1

                era5_file = self.era5_dir / f'era5-land_t2m_not_nan_{year}{month:02d}.nc'
                if not era5_file.exists():
                    continue

                print(f"ERA5 {year}-{month:02d} 로드 중...", end=" ")
                ds = xr.open_dataset(era5_file, decode_timedelta=False)
                # shape: (days*4, 128, 128)
                era5_array = ds.t2m.values.astype(np.float32)

                self.era5_data[year][month] = era5_array
                ds.close()

                size_mb = era5_array.nbytes / (1024 ** 2)
                print(f"완료 ({size_mb:.1f} MB)")

        # SEAS5 데이터 로드
        for year in self.years:
            seas5_file = self.seas5_dir / f'seas5_t2m_{year}.nc'
            if not seas5_file.exists():
                print(f"경고: {seas5_file} 없음, 건너뜁니다.")
                continue

            print(f"SEAS5 {year} 로드 중...", end=" ")
            ds = xr.open_dataset(seas5_file, decode_timedelta=False)
            # all member
            seas5_array = ds.t2m.values.astype(np.float32)  # shape: (25, 125, 32, 32)
            quantiles = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
            seas5_array = np.quantile(seas5_array, quantiles, axis=0)  # shape: (5, 125, 32, 32)

            '''# mean, min, max member
            seas5_array = ds.t2m.values.astype(np.float32)  # shape: (25, 125, 32, 32)
            seas5_mean = seas5_array.mean(axis=0, keepdims=True)  # (1, 125, 32, 32)
            seas5_min = seas5_array.min(axis=0, keepdims=True)  # (1, 125, 32, 32)
            seas5_max = seas5_array.max(axis=0, keepdims=True)  # (1, 125, 32, 32)
            seas5_array = np.concatenate([seas5_mean, seas5_min, seas5_max], axis=0)  # (3, 125, 32, 32)'''

            '''# mean member
            seas5_array = ds.t2m.values.astype(np.float32)  # shape: (25, 125, 32, 32)
            seas5_mean = seas5_array.mean(axis=0, keepdims=True)  # (1, 125, 32, 32)
            seas5_array = np.concatenate([seas5_mean], axis=0)  # (3, 125, 32, 32)'''

            num_ensembles = seas5_array.shape[0]

            self.seas5_data[year] = seas5_array
            ds.close()

            # ERA5 0시를 끼워넣어 (12, 125, 32, 32)로 만들기
            new_seas5 = np.zeros((num_ensembles, 12, 125, 32, 32), dtype=np.float32)

            for ensemble_idx in range(num_ensembles):
                for month in range(1, 13):
                    month_idx = month - 1
                    if month in self.era5_data[year]:
                        new_seas5[ensemble_idx, month_idx, 0] = self.era5_data[year][month][0].reshape(32, 4, 32, 4).mean(axis=(1, 3))
                        new_seas5[ensemble_idx, month_idx, 1:] = seas5_array[ensemble_idx, month_idx]

            self.seas5_data[year] = new_seas5

            size_mb = seas5_array.nbytes / (1024 ** 2)
            print(f"완료 ({size_mb:.1f} MB)")

        print("=" * 60)
        print("데이터 RAM 적재 완료!")
        print("=" * 60)

    def _make_season_map(self):
        days = np.arange(1, 366)
        rad = 2 * np.pi * (days - 1) / 365
        self.season_map_365_sin = np.sin(rad)  # -1 ~ 1
        self.season_map_365_cos= np.cos(rad)  # -1 ~ 1

        days = np.arange(1, 367)
        rad = 2 * np.pi * (days - 1) / 366
        self.season_map_366_sin = np.sin(rad)  # -1 ~ 1
        self.season_map_366_cos = np.cos(rad)  # -1 ~ 1

    def _make_coordinate_maps(self):

        ds = xr.open_dataset(self.seas5_dir / f'seas5_t2m_1981.nc', decode_timedelta=False)

        lats = ds.latitude.values
        lons = ds.longitude.values

        # 1차원인 경우 2차원 그리드로 확장
        if lats.ndim == 1:
            lon_grid, lat_grid = np.meshgrid(lons, lats)
        else:
            lat_grid = lats
            lon_grid = lons

        # 위도 정규화 (0~1)
        lat_min, lat_max = lat_grid.min(), lat_grid.max()
        lat_norm = (lat_grid - lat_min) / (lat_max - lat_min)

        # 경도 정규화 (0~1)
        lon_min, lon_max = lon_grid.min(), lon_grid.max()
        lon_norm = (lon_grid - lon_min) / (lon_max - lon_min)

        self.coord_map_lat = torch.from_numpy(lat_norm).float().unsqueeze(0)  # (1, 32, 32)
        self.coord_map_lon = torch.from_numpy(lon_norm).float().unsqueeze(0)  # (1, 32, 32)

        ds.close()

    def _get_day_of_year(self, year, month, day):
        target_date = date(year, month, day)
        day_of_year = target_date.timetuple().tm_yday
        return day_of_year

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        year = sample['year']
        month = sample['month']
        day = sample['day']

        start_idx = (day - 1) * 4
        end_idx = start_idx + 4

        lr_ensemble = self.seas5_data[year][:, month - 1, start_idx:end_idx].mean(axis=1)  # (25, 32, 32)
        lr_tensor = torch.from_numpy(lr_ensemble).float()  # (25, 32, 32)

        hr_data = self.era5_data[year][month][start_idx:end_idx].mean(axis=0)
        hr_tensor = torch.from_numpy(hr_data).float()
        hr_tensor = hr_tensor.unsqueeze(0)  # (128,128) -> (1,128,128)

        if self.transform:
            lr_tensor = self.transform(lr_tensor)
        if self.target_transform:
            hr_tensor = self.target_transform(hr_tensor)

        #add dem data
        lr_tensor = torch.cat([lr_tensor, self.h_lr], dim=0)

        #add season data
        days = self._get_day_of_year(sample['year'], sample['month'], sample['day'])
        if (sample['year'] % 4 == 0 and sample['year'] % 100 != 0) or (sample['year'] % 400 == 0):
            sin_value = self.season_map_366_sin[days - 1]
            cos_value = self.season_map_366_cos[days - 1]
        else:
            sin_value = self.season_map_365_sin[days - 1]
            cos_value = self.season_map_365_cos[days - 1]
        season_map0 = torch.full((1, 32, 32), (sin_value + 1) / 2, device=lr_tensor.device)
        season_map1 = torch.full((1, 32, 32), (cos_value + 1) / 2, device=lr_tensor.device)

        lr_tensor = torch.cat([lr_tensor, season_map0], dim=0)
        lr_tensor = torch.cat([lr_tensor, season_map1], dim=0)

        # 위도, 경도 정보 추가 (채널 4, 5)
        #lr_tensor = torch.cat([lr_tensor, self.coord_map_lat.to(lr_tensor.device)], dim=0)
        #lr_tensor = torch.cat([lr_tensor, self.coord_map_lon.to(lr_tensor.device)], dim=0)

        return {'lr': lr_tensor, 'hr': hr_tensor}

"""
# 데이터셋 생성
dem_lr = torch.rand(1, 32, 32)

dataloader = DataLoader(
    ClimateSRDataset('D:/work/lunwen/python/db/seas5_32x32',
                     'D:/work/lunwen/python/db/era5-land_128x128',
                     range(1981, 1983),
                     dem_lr,
                     SimpleTemperatureNorm(),
                     SimpleTemperatureNorm()),
    batch_size=1,
    shuffle=True,
    drop_last=True,
    num_workers=0,
)

import time
start = time.perf_counter()

batch = next(iter(dataloader))
batch = next(iter(dataloader))
batch = next(iter(dataloader))
batch = next(iter(dataloader))
batch = next(iter(dataloader))
batch = next(iter(dataloader))
batch = next(iter(dataloader))
batch = next(iter(dataloader))
batch = next(iter(dataloader))
batch = next(iter(dataloader))

print(f"LR shape: {batch['lr'].shape}")  # (B=2, T=120, C=4, H=32, W=32)
print(f"HR shape: {batch['hr'].shape}")  # (B=2, T=120, C=1, H=32, W=32)
print(f"LR dtype: {batch['lr'].dtype}")
print(f"HR dtype: {batch['hr'].dtype}")
"""