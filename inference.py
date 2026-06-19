"""
Test SRGAN model for super-resolution of climate data
Using pretrained models from epoch 12
"""

import argparse
import os
import matplotlib.pyplot as plt

import torch.nn.functional as F
from torchvision.utils import save_image

from models import GeneratorRRDB
from datasets_daily_preload import *
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint_epoch", type=int, default=41, help="epoch of checkpoint to load")
parser.add_argument("--batch_size", type=int, default=1, help="size of the batches")
parser.add_argument("--hr_height", type=int, default=128, help="high res. image height")
parser.add_argument("--hr_width", type=int, default=128, help="high res. image width")
parser.add_argument("--channels", type=int, default=1, help="number of image channels")
parser.add_argument("--test_years", type=list, default=range(2022, 2023), help="years to test")
parser.add_argument("--residual_blocks", type=int, default=16, help="number of RRDB blocks in generator")
opt = parser.parse_args()

# Create output directories
os.makedirs("test_results", exist_ok=True)
os.makedirs(f"test_results/images_{opt.checkpoint_epoch}", exist_ok=True)

# Set device
cuda = torch.cuda.is_available()
device = torch.device("cuda" if cuda else "cpu")
print(f"Using device: {device}")

hr_shape = (opt.hr_height, opt.hr_width)

# Initialize generator
generator = GeneratorRRDB(
    channels_in=10,
    channels_out=1,
    filters=64,
    num_res_blocks=opt.residual_blocks
).to(device)
generator = generator.to(device)

# Load pretrained model
checkpoint_path = f"saved_models/summer/generator_{opt.checkpoint_epoch}.pth"
if os.path.exists(checkpoint_path):
    generator.load_state_dict(torch.load(checkpoint_path, map_location=device))
    print(f"Loaded generator from {checkpoint_path}")
else:
    raise FileNotFoundError(f"Checkpoint {checkpoint_path} not found!")

generator.eval()  # Set to evaluation mode


# Load elevation data (static feature)
def load_elevation_data():
    # Low-res elevation (SEAS5)
    elev_ds_lr = xr.open_dataset('D:/work/lunwen/python/db/elevation_32x32.nc')
    elevation_lr = elev_ds_lr.elevation.values
    elev_tensor_lr = torch.from_numpy(elevation_lr.astype(np.float32)).float().unsqueeze(0)

    # Normalize
    min_val_lr = elev_tensor_lr.min()
    max_val_lr = elev_tensor_lr.max()
    h_lr = (elev_tensor_lr - min_val_lr) / (max_val_lr - min_val_lr)
    h_lr = torch.sqrt(h_lr)

    # High-res elevation (ERA5-Land)
    elev_ds_hr = xr.open_dataset('D:/work/lunwen/python/db/elevation_128x128.nc')
    elevation_hr = elev_ds_hr.elevation.values
    elev_tensor_hr = torch.from_numpy(elevation_hr.astype(np.float32)).float()

    # Normalize
    min_val_hr = elev_tensor_hr.min()
    max_val_hr = elev_tensor_hr.max()
    elev_tensor_hr = (elev_tensor_hr - min_val_hr) / (max_val_hr - min_val_hr)
    h_hr = elev_tensor_hr.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    h_hr = torch.sqrt(h_hr)

    return h_lr, h_hr


# Load elevation data
h_lr, h_hr = load_elevation_data()
h_lr = h_lr.to(device)
h_hr = h_hr.to(device)

# Prepare test dataset
temp_norm = SimpleTemperatureNorm()
test_dataset = ClimateSRDataset(
    'D:/work/lunwen/python/db/seas5_32x32/',
    'D:/work/lunwen/python/db/era5-land_128x128/',
    opt.test_years,
    h_lr.cpu(),
    temp_norm,
    temp_norm
)

test_dataloader = DataLoader(
    test_dataset,
    batch_size=opt.batch_size,
    shuffle=False,
    drop_last=False,
    num_workers=0
)

print(f"Test dataset size: {len(test_dataset)} samples")
print(f"Test years: {opt.test_years}")

gen_hr_list = []
time_list = []
current_year = -1

# Testing loop
with torch.no_grad():  # No gradient computation needed for testing
    for i, imgs in enumerate(test_dataloader):
        # Move data to device
        imgs_lr = imgs["lr"].to(device)
        imgs_hr = imgs["hr"].to(device)

        # Generate super-resolved image
        # Note: h_hr is repeated for batch size
        h_hr_batch = h_hr.repeat(imgs_lr.size(0), 1, 1, 1)
        gen_hr = generator(imgs_lr)

        sample = test_dataset.samples[i]
        year = sample['year']
        month = sample['month']
        day = sample['day']
        hour = 0

        _, days = calendar.monthrange(year, month)
        if day == days + 1:
            day = days
            hour = 6

        timestamp = pd.Timestamp(
            year=int(year),
            month=int(month),
            day=day,
            hour=int(hour)
        )

        gen_hr_np = gen_hr.cpu().numpy().squeeze(0).squeeze(0)

        if current_year != -1 and current_year != year:
            # xarray DataArray
            gen_hr_all = np.stack(gen_hr_list, axis=0)
            gen_hr_xr = xr.DataArray(
                gen_hr_all,
                coords={
                    'time': time_list,
                    'lat': np.arange(gen_hr_all.shape[1]),
                    'lon': np.arange(gen_hr_all.shape[2])
                },
                dims=['time', 'lat', 'lon'],
                name='t2m'
            )

            # save
            gen_hr_xr.to_netcdf(f'generator_db/esrgan_128x128_{current_year}.nc')
            print(f"저장 완료: 총 {len(time_list)} 개 샘플")

            current_year = year
            gen_hr_list = []
            time_list = []

        if current_year == -1:
            current_year = year

        time_list.append(timestamp)
        gen_hr_list.append(gen_hr_np)

        print(f"[Sample {i + 1}/{len(test_dataloader)}]")

        # Save visualization
        if i % 20 == 0:  # Save first 20 samples
            # Prepare images for saving
            imgs_lr_vis = imgs_lr[:, 0:1, :, :]
            imgs_lr_vis = F.interpolate(imgs_lr_vis, scale_factor=4, mode='bilinear')

            # Create comparison grid
            comparison = torch.cat([
                imgs_lr_vis[0:1],  # LR (upsampled)
                gen_hr[0:1],  # SR (generated)
                imgs_hr[0:1],  # HR (ground truth)
                h_hr_batch[0:1]  # Elevation
            ], dim=-1)

            # Save image
            save_image(comparison, f"test_results/images_{opt.checkpoint_epoch}/sample_{i:04d}.png", normalize=True)

    # xarray DataArray
    gen_hr_all = np.stack(gen_hr_list, axis=0)
    gen_hr_xr = xr.DataArray(
        gen_hr_all,
        coords={
            'time': time_list,
            'lat': np.arange(gen_hr_all.shape[1]),
            'lon': np.arange(gen_hr_all.shape[2])
        },
        dims=['time', 'lat', 'lon'],
        name='t2m'
    )

    # NetCDF save
    gen_hr_xr.to_netcdf(f'generator_db/esrgan_128x128_{current_year}.nc')
    print(f"Saved: {len(time_list)} samples in total")
