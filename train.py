"""
ESRGAN for Climate Data Super-Resolution (32x32 → 128x128)
Simplified version without FeatureExtractor, using L1 pixel loss only.
"""

import argparse
import os
import sys
from torchvision.utils import save_image, make_grid
from torch.autograd import Variable
from models import *
from datasets_daily_preload import *
import torch.nn as nn
import torch
import torch.optim as optim

os.makedirs("images", exist_ok=True)
os.makedirs("saved_models", exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument("--epoch", type=int, default=0, help="epoch to start training from")
parser.add_argument("--n_epochs", type=int, default=50, help="number of epochs of training")
parser.add_argument("--dataset_name", type=str, default="climate_data", help="name of the dataset")
parser.add_argument("--batch_size", type=int, default=16, help="size of the batches")
parser.add_argument("--lr", type=float, default=0.0002, help="adam: learning rate")
parser.add_argument("--b1", type=float, default=0.5, help="adam: decay of first order momentum of gradient")
parser.add_argument("--b2", type=float, default=0.999, help="adam: decay of first order momentum of gradient")
parser.add_argument("--decay_epoch", type=int, default=100, help="epoch from which to start lr decay")
parser.add_argument("--n_cpu", type=int, default=0, help="number of cpu threads to use during batch generation")
parser.add_argument("--hr_height", type=int, default=128, help="high res. image height")
parser.add_argument("--hr_width", type=int, default=128, help="high res. image width")
parser.add_argument("--channels", type=int, default=1, help="number of image channels")
parser.add_argument("--sample_interval", type=int, default=200, help="interval between saving image samples")
parser.add_argument("--checkpoint_interval", type=int, default=1, help="interval between model checkpoints")
parser.add_argument("--residual_blocks", type=int, default=16, help="number of RRDB blocks in generator")
parser.add_argument("--lambda_adv", type=float, default=5e-3, help="adversarial loss weight")
opt = parser.parse_args()
print(opt)

cuda = torch.cuda.is_available()
device = torch.device("cuda" if cuda else "cpu")

hr_shape = (opt.hr_height, opt.hr_width)

# Initialize generator and discriminator
generator = GeneratorRRDB(
    channels_in=11,
    channels_out=opt.channels,
    filters=64,
    num_res_blocks=16
).to(device)

discriminator = Discriminator(input_shape=(opt.channels, *hr_shape)).to(device)

criterion_GAN = torch.nn.MSELoss().to(device)
criterion_content = torch.nn.L1Loss().to(device)  # Pixel-wise L1 Loss

if cuda:
    generator = generator.cuda()
    discriminator = discriminator.cuda()
    criterion_GAN = criterion_GAN.cuda()
    criterion_content = criterion_content.cuda()

if opt.epoch != 0:
    # Load pretrained models
    generator.load_state_dict(torch.load("saved_models/generator_%d.pth" % (opt.epoch-1)))
    discriminator.load_state_dict(torch.load("saved_models/discriminator_%d.pth" % (opt.epoch-1)))
    print(f"Loaded models from epoch {opt.epoch}")

# Optimizers
optimizer_G = torch.optim.Adam(generator.parameters(), lr=opt.lr, betas=(opt.b1, opt.b2))
optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=opt.lr, betas=(opt.b1, opt.b2))

def custom_lr_lambda(epoch):
    if epoch <= 20:
        return 1.0        # base_lr * 1.0 = 0.0002
    elif epoch <= 30:
        return 0.25       # base_lr * 0.25 = 0.00005
    elif epoch <= 40:
        return 0.10       # base_lr * 0.10 = 0.00002
    elif epoch <= 50:
        return 0.05       # base_lr * 0.05 = 0.00001
    else:
        return 0.05       # 50epoch

scheduler = optim.lr_scheduler.LambdaLR(optimizer_G, lr_lambda=custom_lr_lambda)

Tensor = torch.cuda.FloatTensor if cuda else torch.Tensor

# Load dem data
print("Loading DEM data...")
elev_ds = xr.open_dataset('data/elevation_32x32.nc')
elevation_data = elev_ds.elevation.values
elev_tensor = torch.from_numpy(elevation_data.astype(np.float32)).float()
h_lr = elev_tensor.unsqueeze(0)
min_val = h_lr.min()
max_val = h_lr.max()
h_lr = (h_lr - min_val) / (max_val - min_val)
h_lr = torch.sqrt(h_lr)

elev_ds = xr.open_dataset('data/elevation_128x128.nc')
elevation_data = elev_ds.elevation.values
elev_tensor = torch.from_numpy(elevation_data.astype(np.float32)).float()
h_hr = elev_tensor.unsqueeze(0)
min_val = h_hr.min()
max_val = h_hr.max()
h_hr = (h_hr - min_val) / (max_val - min_val)
h_hr = torch.sqrt(h_hr)
h_hr = h_hr.unsqueeze(0).repeat(opt.batch_size, 1, 1, 1)

if cuda:
    h_hr = h_hr.cuda()

# Load t2m data
print("Loading temperature data...")
temp_norm = SimpleTemperatureNorm()
dataloader = DataLoader(
    ClimateSRDataset('data/seas5_32x32',
                     'data/era5-land_128x128',
                     range(1981, 2016),
                     h_lr,
                     temp_norm,
                     temp_norm),
    batch_size=opt.batch_size,
    shuffle=True,
    drop_last=True,
    num_workers=opt.n_cpu,
)

print(f"Dataset loaded: {len(dataloader)} batches per epoch")

# ----------
#  Training
# ----------

for epoch in range(opt.epoch, opt.n_epochs):
    for i, imgs in enumerate(dataloader):

        # Configure model input
        imgs_lr = Variable(imgs["lr"].type(Tensor))
        imgs_hr = Variable(imgs["hr"].type(Tensor))

        # Adversarial ground truths
        valid = Variable(Tensor(np.ones((imgs_lr.size(0), *discriminator.output_shape))), requires_grad=False)
        fake = Variable(Tensor(np.zeros((imgs_lr.size(0), *discriminator.output_shape))), requires_grad=False)

        # ------------------
        #  Train Generators
        # ------------------

        optimizer_G.zero_grad()

        # Generate a high resolution image from low resolution input
        gen_hr = generator(imgs_lr)

        # Adversarial loss (Standard GAN - SRGAN 방식)
        loss_GAN = criterion_GAN(discriminator(gen_hr), valid)

        # Content loss (Pixel-wise L1 - FeatureExtractor 없음)
        loss_content = criterion_content(gen_hr, imgs_hr)

        # Total loss
        loss_G = loss_content + opt.lambda_adv * loss_GAN

        loss_G.backward()
        optimizer_G.step()

        # ---------------------
        #  Train Discriminator
        # ---------------------

        optimizer_D.zero_grad()

        # Loss of real and fake images (Standard GAN)
        loss_real = criterion_GAN(discriminator(imgs_hr), valid)
        loss_fake = criterion_GAN(discriminator(gen_hr.detach()), fake)

        # Total loss
        loss_D = (loss_real + loss_fake) / 2

        loss_D.backward()
        optimizer_D.step()

        # --------------
        #  Log Progress
        # --------------

        sys.stdout.write(
            "[Epoch %d/%d] [Batch %d/%d] [D loss: %f] [G loss: %f] [Content: %f] [GAN: %f]\n"
            % (epoch, opt.n_epochs, i, len(dataloader),
               loss_D.item(), loss_G.item(), loss_content.item(), loss_GAN.item())
        )

        batches_done = epoch * len(dataloader) + i
        if batches_done % opt.sample_interval == 0:
            # Save image grid with upsampled inputs and ESRGAN outputs
            imgs_lr_display = imgs_lr[:, 0:1, :, :]
            imgs_lr_display = nn.functional.interpolate(imgs_lr_display, size=(128, 128), mode='bilinear', align_corners=False)

            gen_hr_grid = make_grid(gen_hr, nrow=1, normalize=False)
            imgs_lr_grid = make_grid(imgs_lr_display, nrow=1, normalize=False)
            imgs_hr_grid = make_grid(imgs_hr, nrow=1, normalize=False)
            h_hr_display = make_grid(h_hr[:imgs_lr.size(0)], nrow=1, normalize=True)

            img_grid = torch.cat((imgs_lr_grid, gen_hr_grid, imgs_hr_grid, h_hr_display), -1)
            save_image(img_grid, "images/%d.png" % batches_done, normalize=False)

    scheduler.step()

    if opt.checkpoint_interval != -1 and epoch % opt.checkpoint_interval == 0:
        # Save model checkpoints
        torch.save(generator.state_dict(), "saved_models/generator_%d.pth" % epoch)
        torch.save(discriminator.state_dict(), "saved_models/discriminator_%d.pth" % epoch)
        print(f"Checkpoint saved at epoch {epoch}")