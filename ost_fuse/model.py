from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import orthogonal


@dataclass
class OSTConfig:
    window_size: int = 100
    eval_stride: int = 1
    rank_ratio: float = 0.25
    d_model: int = 64
    dilations: Tuple[int, int, int] = (1, 3, 9)
    use_fft: bool = True
    heteroscedastic: bool = True
    batch_size: int = 128
    epochs: int = 25
    lr: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 42


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class GlobalOrthonormalSubspace(nn.Module):
    """Orthogonal direct-sum partition R^D = S + S^perp via Stiefel trivialization."""

    def __init__(self, num_channels: int, rank_ratio: float = 0.25):
        super().__init__()
        self.num_channels = int(num_channels)
        self.rank = (
            max(1, min(self.num_channels - 1, int(self.num_channels * rank_ratio)))
            if self.num_channels > 1
            else 1
        )
        self.basis = orthogonal(nn.Linear(self.rank, self.num_channels, bias=False))
        self.centroid = nn.Parameter(torch.zeros(self.num_channels))

    def forward(self, x_last: torch.Tensor):
        basis_u = self.basis.weight
        diff = x_last - self.centroid
        coords = diff @ basis_u
        e_perp = diff - (coords @ basis_u.T)
        return e_perp, basis_u


class CausalSpectralTemporal(nn.Module):
    """Channel-independent causal dilated convolutional + normalized rFFT predictor."""

    def __init__(
        self,
        hist_len: int = 99,
        d_model: int = 64,
        dilations: Tuple[int, int, int] = (1, 3, 9),
        use_fft: bool = True,
    ):
        super().__init__()
        c_mid = max(16, d_model // 2)
        self.d1, self.d2, self.d3 = dilations
        self.use_fft = use_fft
        self.conv1 = nn.Conv1d(1, c_mid, kernel_size=5, padding=0, dilation=self.d1)
        self.conv2 = nn.Conv1d(c_mid, c_mid, kernel_size=5, padding=0, dilation=self.d2)
        self.conv3 = nn.Conv1d(c_mid, d_model, kernel_size=5, padding=0, dilation=self.d3)
        n_freq = hist_len // 2 + 1
        self.freq_proj = nn.Linear(n_freq, d_model) if use_fft else None
        in_head = 2 * d_model if use_fft else d_model
        self.pred_head = nn.Sequential(
            nn.Linear(in_head, d_model),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(d_model, 1),
        )

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        bsz, win_len, n_ch = windows.shape
        hist = windows[:, :-1, :]
        target = windows[:, -1, :]
        win_mean = hist.mean(dim=1, keepdim=True)
        hist_c = hist - win_mean
        target_c = target - win_mean.squeeze(1)

        x = hist_c.permute(0, 2, 1).reshape(bsz * n_ch, 1, win_len - 1)
        h = F.gelu(self.conv1(F.pad(x, (4 * self.d1, 0))))
        h = h + F.gelu(self.conv2(F.pad(h, (4 * self.d2, 0))))
        h = F.gelu(self.conv3(F.pad(h, (4 * self.d3, 0))))
        f_time = h[:, :, -1]

        if self.use_fft and self.freq_proj is not None:
            with torch.amp.autocast(device_type=windows.device.type, enabled=False):
                x_fp32 = hist_c.permute(0, 2, 1).reshape(bsz * n_ch, win_len - 1).float()
                fft_mag = torch.fft.rfft(x_fp32, dim=1).abs()
                fft_norm = fft_mag / (fft_mag.sum(dim=1, keepdim=True) + 1e-6)
            f_freq = F.gelu(self.freq_proj(fft_norm))
            feats = torch.cat([f_time, f_freq], dim=-1)
        else:
            feats = f_time

        pred_c = self.pred_head(feats).view(bsz, n_ch)
        return target_c - pred_c


class OSTFuse(nn.Module):
    """OST-Fuse dual-branch orthogonal subspace-temporal detector."""

    def __init__(
        self,
        window_size: int,
        num_channels: int,
        rank_ratio: float = 0.25,
        d_model: int = 64,
        dilations: Tuple[int, int, int] = (1, 3, 9),
        use_fft: bool = True,
        heteroscedastic: bool = True,
        track_raw_scale: bool = False,
    ):
        super().__init__()
        self.heteroscedastic = heteroscedastic
        self.track_raw_scale = track_raw_scale and heteroscedastic
        self.subspace = GlobalOrthonormalSubspace(num_channels, rank_ratio=rank_ratio)
        self.temporal = CausalSpectralTemporal(
            hist_len=window_size - 1,
            d_model=d_model,
            dilations=dilations,
            use_fft=use_fft,
        )
        if heteroscedastic:
            self.log_var_perp = nn.Parameter(torch.zeros(num_channels))
            self.log_var_par = nn.Parameter(torch.zeros(num_channels))
            if self.track_raw_scale:
                self.log_var_raw = nn.Parameter(torch.zeros(num_channels))

    def forward(self, windows: torch.Tensor):
        e_perp, basis_u = self.subspace(windows[:, -1, :])
        e_raw = self.temporal(windows)
        u_det = basis_u.detach()
        e_par = (e_raw @ u_det) @ u_det.T

        if self.heteroscedastic:
            s_perp = self.log_var_perp.clamp(-2.0, 3.0)
            s_par = self.log_var_par.clamp(-2.0, 3.0)
            loss = (
                0.5 * (torch.exp(-s_perp) * (e_perp.pow(2) + 1e-4) + s_perp).mean()
                + 0.5 * (torch.exp(-s_par) * (e_par.pow(2) + 1e-4) + s_par).mean()
            )
            if self.track_raw_scale:
                s_raw = self.log_var_raw.clamp(-2.0, 3.0)
                loss = loss + 0.5 * (torch.exp(-s_raw) * (e_raw.detach().pow(2) + 1e-4) + s_raw).mean()
            p_perp = e_perp.abs() * torch.exp(-0.5 * s_perp)
            p_par = e_par.abs() * torch.exp(-0.5 * s_par)
        else:
            loss = 0.5 * ((e_perp.pow(2) + 1e-4).mean() + (e_par.pow(2) + 1e-4).mean())
            p_perp = e_perp.abs()
            p_par = e_par.abs()

        return loss, p_perp, p_par, (e_perp, e_par, e_raw)


def initialize_global_eigh(model: OSTFuse, train_norm: np.ndarray) -> None:
    """Initialize Stiefel basis and centroid via eigendecomposition on training data."""
    sub = model.subspace
    n_ch, rank = sub.num_channels, sub.rank
    stride = max(1, len(train_norm) // 10000)
    x_sub = train_norm[::stride].astype(np.float64)
    g_mean = x_sub.mean(axis=0, keepdims=True)
    xc = x_sub - g_mean
    cov = (xc.T @ xc) / max(1, len(xc) - 1) + 1e-5 * np.eye(n_ch)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1][:rank]
    u_init = eigvecs[:, order].copy()

    with torch.no_grad():
        sub.centroid.copy_(torch.tensor(g_mean.squeeze(0), dtype=sub.centroid.dtype, device=sub.centroid.device))
        sub.basis.weight = torch.tensor(u_init, dtype=torch.float32, device=sub.centroid.device)
