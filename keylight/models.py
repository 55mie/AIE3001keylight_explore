from __future__ import annotations

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None
    nn = object


if torch is not None:
    class ResidualConv(nn.Module):
        def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
            super().__init__()
            self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
            self.norm1 = nn.BatchNorm2d(out_channels)
            self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
            self.norm2 = nn.BatchNorm2d(out_channels)
            self.skip = nn.Identity() if in_channels == out_channels and stride == 1 else nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            self.act = nn.GELU()

        def forward(self, x):
            y = self.act(self.norm1(self.conv1(x)))
            y = self.norm2(self.conv2(y))
            return self.act(y + self.skip(x))


    class RGBDKeyCNN(nn.Module):
        """Spatio-temporal CNN; input [B,T,C,H,W], output key and hand-action logits."""
        def __init__(self, frames: int = 8, channels: int = 4, key_classes: int = 5, hand_classes: int = 3):
            super().__init__()
            self.frames = frames
            self.channels = channels
            in_channels = frames * channels
            self.backbone = nn.Sequential(
                ResidualConv(in_channels, 12),
                nn.MaxPool2d(2),
                ResidualConv(12, 20),
                nn.MaxPool2d(2),
                ResidualConv(20, 28),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Dropout(0.20),
            )
            self.key_head = nn.Linear(28, key_classes)
            self.hand_head = nn.Linear(28, hand_classes)

        def forward(self, clip):
            if clip.ndim != 5 or clip.shape[1] != self.frames or clip.shape[2] != self.channels:
                raise ValueError(f"Expected [B,{self.frames},{self.channels},H,W]")
            x = clip.flatten(1, 2)
            z = self.backbone(x)
            return self.key_head(z), self.hand_head(z)


    class TemporalBlock(nn.Module):
        def __init__(self, in_channels: int, out_channels: int, dilation: int, dropout: float = 0.15):
            super().__init__()
            padding = dilation
            self.net = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 3, padding=padding, dilation=dilation),
                nn.BatchNorm1d(out_channels), nn.GELU(), nn.Dropout(dropout),
                nn.Conv1d(out_channels, out_channels, 3, padding=padding, dilation=dilation),
                nn.BatchNorm1d(out_channels),
            )
            self.skip = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
            self.act = nn.GELU()

        def forward(self, x):
            return self.act(self.net(x) + self.skip(x))


    class MotionTCN(nn.Module):
        """Dilated temporal model over per-key depth, visibility and hand-motion features."""
        def __init__(self, feature_count: int = 28, key_classes: int = 5, hand_classes: int = 3):
            super().__init__()
            self.blocks = nn.Sequential(
                TemporalBlock(feature_count, 24, 1),
                TemporalBlock(24, 32, 2),
                TemporalBlock(32, 32, 4),
            )
            self.key_head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(32, key_classes))
            self.hand_head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(32, hand_classes))

        def forward(self, features):
            if features.ndim != 3:
                raise ValueError("Expected [B,T,F]")
            z = self.blocks(features.transpose(1, 2))
            return self.key_head(z), self.hand_head(z)
else:
    class RGBDKeyCNN:  # pragma: no cover
        def __init__(self, *args, **kwargs):
            raise ImportError("Install torch to use RGBDKeyCNN")

    class MotionTCN:  # pragma: no cover
        def __init__(self, *args, **kwargs):
            raise ImportError("Install torch to use MotionTCN")
