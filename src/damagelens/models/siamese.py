import torch
from segmentation_models_pytorch.base import SegmentationHead
from segmentation_models_pytorch.decoders.unet.decoder import UnetDecoder
from segmentation_models_pytorch.encoders import get_encoder
from torch import nn

FUSIONS = ("diff", "concat")


class SiameseUnet(nn.Module):
    """Shared-weight encoder on pre and post, per-level feature fusion, one U-Net decoder.

    Takes the same normalized 6-channel input as the early-fusion U-Net (pre RGB, post RGB),
    so predict/train/evaluate need no changes.
    fusion="diff":   |f_pre - f_post| (direction-blind, the classic FC-Siam-diff)
    fusion="concat": 1x1 conv over [f_pre, f_post, |f_pre - f_post|] (keeps which side changed)
    """

    def __init__(self, classes: int = 1, encoder: str = "resnet18", pretrained: bool = True, fusion: str = "concat",
                 decoder_channels=(256, 128, 64, 32, 16)):
        super().__init__()
        if fusion not in FUSIONS:
            raise ValueError(f"fusion must be one of {FUSIONS}, got {fusion!r}")
        self.fusion = fusion
        self.encoder = get_encoder(encoder, in_channels=3, depth=len(decoder_channels), weights="imagenet" if pretrained else None)
        ch = self.encoder.out_channels
        if fusion == "concat":
            self.fuse = nn.ModuleList(
                nn.Sequential(nn.Conv2d(3 * c, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True)) if i else nn.Identity()
                for i, c in enumerate(ch))
        self.decoder = UnetDecoder(encoder_channels=ch, decoder_channels=decoder_channels, n_blocks=len(decoder_channels))
        self.segmentation_head = SegmentationHead(decoder_channels[-1], classes, kernel_size=3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fa, fb = self.encoder(x[:, :3]), self.encoder(x[:, 3:])
        if self.fusion == "diff":
            feats = [(a - b).abs() for a, b in zip(fa, fb, strict=True)]
        else:  # level 0 is the raw image; the decoder drops it
            feats = [b if i == 0 else f(torch.cat([a, b, (a - b).abs()], 1)) for i, (f, a, b) in enumerate(zip(self.fuse, fa, fb, strict=True))]
        return self.segmentation_head(self.decoder(feats))


def build_siamese(classes: int = 1, encoder: str = "resnet18", pretrained: bool = True, fusion: str = "concat") -> nn.Module:
    return SiameseUnet(classes, encoder, pretrained, fusion)


__all__ = ["SiameseUnet", "build_siamese", "FUSIONS"]
