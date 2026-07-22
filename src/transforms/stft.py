import torch
from torch import nn


class LogPowerSpectrogram(nn.Module):
    def __init__(
        self,
        n_fft=1724,
        win_length=1724,
        hop_length=130,
        num_frames=600,
        window_type="blackman",
        center=False,
        eps=1e-12,
    ):
        super().__init__()
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.num_frames = num_frames
        self.center = center
        self.eps = eps

        if window_type == "blackman":
            window = torch.blackman_window(win_length)
        elif window_type == "hann":
            window = torch.hann_window(win_length)
        else:
            raise ValueError(f"Unsupported window_type: {window_type}")

        self.register_buffer("window", window, persistent=False)

    def forward(self, audio):
        if audio.ndim != 2:
            raise ValueError(f"Expected audio with shape [B, T], got {audio.shape}")
        if not torch.is_floating_point(audio):
            raise TypeError(f"Expected floating audio tensor, got {audio.dtype}")
        if not torch.isfinite(audio).all():
            raise ValueError("Audio tensor contains NaN or Inf")

        spectrum = torch.stft(
            audio,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window.to(dtype=audio.dtype),
            center=self.center,
            return_complex=True,
        )
        features = torch.log(spectrum.abs().square().clamp_min(self.eps)).unsqueeze(1)

        expected_shape = (audio.shape[0], 1, self.n_fft // 2 + 1, self.num_frames)
        if tuple(features.shape) != expected_shape:
            raise RuntimeError(
                f"Unexpected STFT shape {tuple(features.shape)}, "
                f"expected {expected_shape}"
            )
        if not torch.isfinite(features).all():
            raise ValueError("STFT features contain NaN or Inf")

        return features
