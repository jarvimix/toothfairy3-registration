"""VoxelMorph-style registration network (Balakrishnan et al., IEEE TMI 2019) and its losses.

moving, fixed --(concat)--> 3D U-Net --> velocity field --(scaling & squaring)--> displacement u
warped(x) = moving(x + u(x))        (spatial transformer, differentiable via grid_sample)
Displacements are in voxels, channel order (z, y, x) like the image array.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- building blocks
class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.conv = nn.Conv3d(c_in, c_out, 3, stride=stride, padding=1)
        self.act = nn.LeakyReLU(0.2)

    def forward(self, x):
        return self.act(self.conv(x))


class UNet3D(nn.Module):
    """Encoder (4 strided convs: 128->8) / decoder (upsampling + skip connections), VoxelMorph channel sizes."""

    def __init__(self, enc=(16, 32, 32, 32), dec=(32, 32, 32, 32, 32, 16, 16)):
        super().__init__()
        self.enc = nn.ModuleList()
        c = 2                                            # moving + fixed stacked as 2 channels
        for ch in enc:
            self.enc.append(ConvBlock(c, ch, stride=2))
            c = ch
        skips = [2] + list(enc[:-1])                     # channels of the skip connections (input, enc0..2)
        self.dec = nn.ModuleList()
        for i in range(len(enc)):
            self.dec.append(ConvBlock(c + skips[-1 - i], dec[i]))
            c = dec[i]
        self.extra = nn.ModuleList()
        for ch in dec[len(enc):]:
            self.extra.append(ConvBlock(c, ch))
            c = ch
        self.out_channels = c

    def forward(self, x):
        feats = [x]
        for layer in self.enc:
            feats.append(layer(feats[-1]))
        x = feats.pop()
        for layer in self.dec:
            x = F.interpolate(x, scale_factor=2, mode="trilinear", align_corners=False)
            x = layer(torch.cat([x, feats.pop()], dim=1))
        for layer in self.extra:
            x = layer(x)
        return x


class SpatialTransformer(nn.Module):
    """Warps an image with a displacement field (in voxels) using grid_sample."""

    def __init__(self, size):
        super().__init__()
        grids = torch.meshgrid([torch.arange(s, dtype=torch.float32) for s in size], indexing="ij")
        self.register_buffer("grid", torch.stack(grids)[None], persistent=False)   # (1, 3, D, H, W)
        self.size = size

    def forward(self, src, flow, mode="bilinear"):
        loc = self.grid + flow
        for i, s in enumerate(self.size):                # normalise voxel coordinates to [-1, 1]
            loc[:, i] = 2 * (loc[:, i] / (s - 1) - 0.5)
        loc = loc.permute(0, 2, 3, 4, 1)[..., [2, 1, 0]]   # grid_sample wants (x, y, z) order last
        return F.grid_sample(src, loc, mode=mode, padding_mode="border", align_corners=True)


class VecInt(nn.Module):
    """Scaling and squaring: integrates a stationary velocity field into a smooth, invertible deformation."""

    def __init__(self, size, steps=7):
        super().__init__()
        self.steps = steps
        self.transformer = SpatialTransformer(size)

    def forward(self, v):
        u = v / (2 ** self.steps)
        for _ in range(self.steps):
            u = u + self.transformer(u, u)
        return u


class VoxelMorph(nn.Module):
    def __init__(self, size=(64, 128, 128), int_steps=7):
        super().__init__()
        self.unet = UNet3D()
        self.flow = nn.Conv3d(self.unet.out_channels, 3, 3, padding=1)
        nn.init.normal_(self.flow.weight, 0, 1e-5)       # start close to the identity transform
        nn.init.zeros_(self.flow.bias)
        self.integrate = VecInt(size, int_steps) if int_steps > 0 else None
        self.transformer = SpatialTransformer(size)

    def forward(self, moving, fixed):
        v = self.flow(self.unet(torch.cat([moving, fixed], dim=1)))
        u = self.integrate(v) if self.integrate is not None else v
        return self.transformer(moving, u), u

    def warp_labels(self, labels, u, n_classes=4):
        """Warp an integer label map with nearest-neighbour sampling (for evaluation)."""
        return self.transformer(labels.float(), u, mode="nearest").long()


# ---------------------------------------------------------------- losses
def ncc_loss(a, b, win=9, eps=1e-5):
    """Negative local normalised cross-correlation over win^3 windows (robust to intensity differences)."""
    k = torch.ones(1, 1, win, win, win, device=a.device)
    pad = win // 2
    n = win ** 3
    sa, sb = F.conv3d(a, k, padding=pad), F.conv3d(b, k, padding=pad)
    saa, sbb, sab = F.conv3d(a * a, k, padding=pad), F.conv3d(b * b, k, padding=pad), F.conv3d(a * b, k, padding=pad)
    cross = sab - sa * sb / n
    va, vb = saa - sa * sa / n, sbb - sb * sb / n
    return -torch.mean(cross * cross / (va * vb + eps))


def smoothness_loss(u):
    """Mean squared spatial gradient of the displacement field (diffusion regulariser)."""
    dz = u[:, :, 1:] - u[:, :, :-1]
    dy = u[:, :, :, 1:] - u[:, :, :, :-1]
    dx = u[:, :, :, :, 1:] - u[:, :, :, :, :-1]
    return (dz.pow(2).mean() + dy.pow(2).mean() + dx.pow(2).mean()) / 3


def dice_loss(warped_onehot, fixed_onehot, eps=1e-5):
    """1 - mean soft Dice over the foreground classes (optional, semi-supervised)."""
    dims = (2, 3, 4)
    inter = (warped_onehot * fixed_onehot).sum(dims)
    union = warped_onehot.sum(dims) + fixed_onehot.sum(dims)
    return 1 - ((2 * inter + eps) / (union + eps))[:, 1:].mean()
