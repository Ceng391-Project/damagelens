import torch
import torch.nn.functional as F


def flip_rotate(x: torch.Tensor, y: torch.Tensor):
    if torch.rand(1) < 0.5: x, y = x.flip(-1), y.flip(-1)
    if torch.rand(1) < 0.5: x, y = x.flip(-2), y.flip(-2)
    k = int(torch.randint(4, (1,)))
    return torch.rot90(x, k, (-2, -1)).contiguous(), torch.rot90(y, k, (-2, -1)).contiguous()


def misregister(x: torch.Tensor, max_px: int) -> torch.Tensor:
    # only the pre channels move: labels are drawn on the post image
    if max_px <= 0:
        return x
    b, _, h, w = x.shape
    d = (torch.rand(b, 2, device=x.device) * 2 - 1) * max_px
    theta = torch.zeros(b, 2, 3, device=x.device); theta[:, 0, 0] = theta[:, 1, 1] = 1
    theta[:, 0, 2], theta[:, 1, 2] = 2 * d[:, 0] / w, 2 * d[:, 1] / h
    grid = F.affine_grid(theta, (b, 3, h, w), align_corners=False)
    pre = F.grid_sample(x[:, :3], grid, mode="bilinear", padding_mode="border", align_corners=False)
    return torch.cat([pre, x[:, 3:]], 1)


def colour_jitter(x: torch.Tensor, p: float = 0.8, strength: float = 0.25) -> torch.Tensor:
    """Apply independent brightness, contrast and per-channel colour jitter to raw [0, 1] pre and post."""
    b, _, _, _ = x.shape
    out = x.clone()
    for s in (0, 3):
        mask = torch.rand(b, device=x.device) < p
        if not mask.any():
            continue
        sub = out[mask, s:s + 3]
        n = sub.shape[0]
        # contrast around per-image channel mean, then per-channel gain and brightness shift
        contrast = 1.0 + (torch.rand(n, 1, 1, 1, device=x.device) * 2 - 1) * strength
        brightness = (torch.rand(n, 1, 1, 1, device=x.device) * 2 - 1) * (strength * 0.5)
        gain = 1.0 + (torch.rand(n, 3, 1, 1, device=x.device) * 2 - 1) * (strength * 0.5)
        mean = sub.mean(dim=(-2, -1), keepdim=True)
        out[mask, s:s + 3] = (((sub - mean) * contrast + mean) * gain + brightness).clamp(0.0, 1.0)
    return out


def random_shadow(x: torch.Tensor, p: float = 0.5, min_scale: float = 0.4, max_scale: float = 0.75) -> torch.Tensor:
    """Simulate a random half-plane shadow on raw [0, 1] pre or post image (multiplies intensity by alpha)."""
    b, _, h, w = x.shape
    out = x.clone()
    yy = torch.linspace(-1.0, 1.0, h, device=x.device).view(1, h, 1)
    xx = torch.linspace(-1.0, 1.0, w, device=x.device).view(1, 1, w)
    for s in (0, 3):
        mask = torch.rand(b, device=x.device) < p
        if not mask.any():
            continue
        n = int(mask.sum())
        angle = torch.rand(n, 1, 1, device=x.device) * (2 * torch.pi)
        offset = (torch.rand(n, 1, 1, device=x.device) * 2 - 1) * 0.6
        proj = xx * torch.cos(angle) + yy * torch.sin(angle) + offset
        # smooth edge to avoid unrealistic hard pixel step
        shadow_mask = torch.sigmoid(proj * 12.0).unsqueeze(1)
        alpha = min_scale + torch.rand(n, 1, 1, 1, device=x.device) * (max_scale - min_scale)
        sub = out[mask, s:s + 3]
        out[mask, s:s + 3] = (sub * (1.0 - shadow_mask * (1.0 - alpha))).clamp(0.0, 1.0)
    return out


def photometric(x: torch.Tensor, colour: bool = False, shadow: bool = False) -> torch.Tensor:
    """Apply colour/shadow augmentation to an NHWC uint8 batch; returns NCHW float on the 0-255 scale."""
    x = x.permute(0, 3, 1, 2).float() / 255
    if colour:
        x = colour_jitter(x)
    if shadow:
        x = random_shadow(x)
    return x * 255
