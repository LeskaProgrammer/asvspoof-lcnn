import torch
from torch import nn


class MFM(nn.Module):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        if x.shape[self.dim] % 2 != 0:
            raise ValueError(
                f"MFM dimension must be even, got shape {tuple(x.shape)} "
                f"on dim {self.dim}"
            )
        first, second = torch.chunk(x, chunks=2, dim=self.dim)
        return torch.maximum(first, second)


class MFMConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels * 2,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
            ),
            MFM(dim=1),
        )

    def forward(self, x):
        return self.net(x)


class MFMLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, out_features * 2),
            MFM(dim=1),
        )

    def forward(self, x):
        return self.net(x)


class LCNN(nn.Module):
    def __init__(
        self,
        input_freq_bins=863,
        input_frames=600,
        num_classes=2,
        dropout=0.75,
        pooled_frames=24,
    ):
        super().__init__()
        self.input_freq_bins = input_freq_bins
        self.input_frames = input_frames
        self.num_classes = num_classes
        self.pooled_frames = pooled_frames

        self.feature_extractor = nn.Sequential(
            MFMConv2d(1, 32, kernel_size=5, stride=1, padding=2),
            nn.MaxPool2d(kernel_size=2, stride=2),
            MFMConv2d(32, 32, kernel_size=1),
            nn.BatchNorm2d(32),
            MFMConv2d(32, 48, kernel_size=3, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(48),
            MFMConv2d(48, 48, kernel_size=1),
            nn.BatchNorm2d(48),
            MFMConv2d(48, 64, kernel_size=3, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            MFMConv2d(64, 64, kernel_size=1),
            nn.BatchNorm2d(64),
            MFMConv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            MFMConv2d(32, 32, kernel_size=1),
            nn.BatchNorm2d(32),
            MFMConv2d(32, 32, kernel_size=3, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        final_freq = self._pooled_size(input_freq_bins, num_pools=4)
        self.temporal_pool = nn.AdaptiveAvgPool2d(
            output_size=(final_freq, pooled_frames)
        )
        flatten_dim = 32 * final_freq * pooled_frames

        self.embedding = MFMLinear(flatten_dim, 80)
        self.final_dropout = nn.Dropout(p=dropout)
        self.final_batch_norm = nn.BatchNorm1d(80)
        self.classifier = nn.Linear(80, num_classes)

        self._init_weights()

    def forward(self, audio, **batch):
        if audio.ndim != 4:
            raise ValueError(f"Expected audio features [B, 1, F, T], got {audio.shape}")
        if audio.shape[1] != 1:
            raise ValueError(f"Expected one feature channel, got {audio.shape[1]}")

        batch_size = audio.shape[0]
        features = self.feature_extractor(audio)
        features = self.temporal_pool(features)
        embedding = self.embedding(torch.flatten(features, start_dim=1))
        embedding = self.final_batch_norm(self.final_dropout(embedding))
        logits = self.classifier(embedding)
        scores = logits[:, 1] - logits[:, 0]

        if tuple(logits.shape) != (batch_size, self.num_classes):
            raise RuntimeError(
                f"Unexpected logits shape {tuple(logits.shape)}, "
                f"expected {(batch_size, self.num_classes)}"
            )
        if not torch.isfinite(logits).all():
            raise ValueError("Logits contain NaN or Inf")
        if not torch.isfinite(scores).all():
            raise ValueError("Scores contain NaN or Inf")

        return {
            "logits": logits,
            "scores": scores,
        }

    @staticmethod
    def _pooled_size(size, num_pools):
        for _ in range(num_pools):
            size = size // 2
        if size <= 0:
            raise ValueError("Input dimensions are too small for LCNN pooling")
        return size

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def __str__(self):
        all_parameters = sum(p.numel() for p in self.parameters())
        trainable_parameters = sum(
            p.numel() for p in self.parameters() if p.requires_grad
        )

        result_info = super().__str__()
        result_info = result_info + f"\nAll parameters: {all_parameters}"
        result_info = result_info + f"\nTrainable parameters: {trainable_parameters}"

        return result_info
