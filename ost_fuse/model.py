from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import orthogonal
from torch.utils.checkpoint import checkpoint


@dataclass
class OSTConfig:
    window_size: int = 100
    eval_stride: int = 1
    rank_ratio: float = 0.25
    d_model: int = 64
    dilations: Tuple[int, int, int] = (1, 3, 9)
    use_fft: bool = False
    heteroscedastic: bool = False
    force_min_rank1: bool = False
    trainable_u: bool = True
    stop_grad_u: bool = True
    project_temporal: bool = True
    use_amp: bool = True
    narrow_2layer: bool = False
    channel_chunk_size: int = 512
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
    """Orthogonal direct-sum partition R^D = S + S^perp with natural r=0 bypass for D<=3."""

    def __init__(
        self,
        num_channels: int,
        rank_ratio: float = 0.25,
        trainable_u: bool = True,
        force_min_rank1: bool = False,
    ):
        super().__init__()
        self.num_channels = int(num_channels)
        self.trainable_u = bool(trainable_u)
        if force_min_rank1:
            self.rank = (
                max(1, min(self.num_channels - 1, int(self.num_channels * rank_ratio)))
                if self.num_channels > 1
                else 1
            )
        else:
            self.rank = (
                min(self.num_channels - 1, int(self.num_channels * rank_ratio))
                if self.num_channels > 1
                else 0
            )
        if self.rank > 0:
            if self.trainable_u:
                # For rectangular real matrices (D > r), PyTorch defaults to
                # Householder dynamic trivialization (orthogonal_map="householder",
                # use_trivialization=True).
                self.basis = orthogonal(nn.Linear(self.rank, self.num_channels, bias=False))
            else:
                self.register_buffer("basis_frozen", torch.eye(self.num_channels, self.rank))
            self.centroid = nn.Parameter(torch.zeros(self.num_channels))

    def get_basis(self):
        if self.rank == 0:
            return None
        return self.basis.weight if self.trainable_u else self.basis_frozen

    def forward(self, x_last: torch.Tensor):
        if self.rank == 0:
            return torch.zeros_like(x_last), None
        basis_u = self.get_basis()
        diff = x_last - self.centroid
        coords = diff @ basis_u
        e_perp = diff - (coords @ basis_u.T)
        return e_perp, basis_u


class CausalDilatedTemporal(nn.Module):
    """Weight-shared channel-independent causal dilated convolutional predictor (optional rFFT add-on)."""

    def __init__(
        self,
        hist_len: int = 99,
        d_model: int = 64,
        dilations: Tuple[int, int, int] = (1, 3, 9),
        use_fft: bool = False,
        narrow_2layer: bool = False,
        channel_chunk_size: int = 512,
    ):
        super().__init__()
        self.narrow_2layer = bool(narrow_2layer)
        self.use_fft = bool(use_fft)
        self.channel_chunk_size = int(channel_chunk_size)
        c_mid = max(16, d_model // 2)
        if self.narrow_2layer:
            self.d1, self.d2, self.d3 = 1, 2, 1
            self.conv1 = nn.Conv1d(1, c_mid, kernel_size=3, padding=0, dilation=1)
            self.conv2 = nn.Conv1d(c_mid, d_model, kernel_size=3, padding=0, dilation=2)
            self.conv3 = None
        else:
            self.d1, self.d2, self.d3 = dilations
            self.conv1 = nn.Conv1d(1, c_mid, kernel_size=5, padding=0, dilation=self.d1)
            self.conv2 = nn.Conv1d(c_mid, c_mid, kernel_size=5, padding=0, dilation=self.d2)
            self.conv3 = nn.Conv1d(c_mid, d_model, kernel_size=5, padding=0, dilation=self.d3)

        n_freq = hist_len // 2 + 1
        self.freq_proj = nn.Linear(n_freq, d_model) if self.use_fft else None
        in_head = 2 * d_model if self.use_fft else d_model
        self.pred_head = nn.Sequential(
            nn.Linear(in_head, d_model),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(d_model, 1),
        )

    def _conv_trunk(self, x: torch.Tensor) -> torch.Tensor:
        if self.narrow_2layer:
            h = F.gelu(self.conv1(F.pad(x, (2, 0))))
            h = F.gelu(self.conv2(F.pad(h, (4, 0))))
        else:
            h = F.gelu(self.conv1(F.pad(x, (4 * self.d1, 0))))
            h = h + F.gelu(self.conv2(F.pad(h, (4 * self.d2, 0))))
            h = F.gelu(self.conv3(F.pad(h, (4 * self.d3, 0))))
        return h[:, :, -1]

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        bsz, win_len, n_ch = windows.shape
        hist = windows[:, :-1, :]
        target = windows[:, -1, :]
        win_mean = hist.mean(dim=1, keepdim=True)
        hist_c = hist - win_mean
        target_c = target - win_mean.squeeze(1)

        x = hist_c.permute(0, 2, 1).reshape(bsz * n_ch, 1, win_len - 1)
        total_streams = x.shape[0]
        use_chunking = self.channel_chunk_size > 0 and total_streams > self.channel_chunk_size

        if use_chunking and not torch.is_grad_enabled() and not self.use_fft:
            pred_chunks = [
                self.pred_head(self._conv_trunk(x[i : i + self.channel_chunk_size]))
                for i in range(0, total_streams, self.channel_chunk_size)
            ]
            pred_c = torch.cat(pred_chunks, dim=0).view(bsz, n_ch)
            return target_c - pred_c

        if use_chunking:
            if self.training and torch.is_grad_enabled():
                f_chunks = [
                    checkpoint(self._conv_trunk, x[i : i + self.channel_chunk_size], use_reentrant=False)
                    for i in range(0, total_streams, self.channel_chunk_size)
                ]
            else:
                f_chunks = [
                    self._conv_trunk(x[i : i + self.channel_chunk_size])
                    for i in range(0, total_streams, self.channel_chunk_size)
                ]
            f_time = torch.cat(f_chunks, dim=0)
        else:
            f_time = self._conv_trunk(x)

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
        use_fft: bool = False,
        heteroscedastic: bool = False,
        trainable_u: bool = True,
        stop_grad_u: bool = True,
        project_temporal: bool = True,
        narrow_2layer: bool = False,
        force_min_rank1: bool = False,
        channel_chunk_size: int = 512,
    ):
        super().__init__()
        self.heteroscedastic = bool(heteroscedastic)
        self.stop_grad_u = bool(stop_grad_u)
        self.project_temporal = bool(project_temporal)
        self.subspace = GlobalOrthonormalSubspace(
            num_channels,
            rank_ratio=rank_ratio,
            trainable_u=trainable_u,
            force_min_rank1=force_min_rank1,
        )
        self.temporal = CausalDilatedTemporal(
            hist_len=window_size - 1,
            d_model=d_model,
            dilations=dilations,
            use_fft=use_fft,
            narrow_2layer=narrow_2layer,
            channel_chunk_size=channel_chunk_size,
        )
        if self.heteroscedastic:
            if self.subspace.rank > 0:
                self.log_var_perp = nn.Parameter(torch.zeros(num_channels))
            self.log_var_par = nn.Parameter(torch.zeros(num_channels))

    def forward(self, windows: torch.Tensor):
        e_perp, basis_u = self.subspace(windows[:, -1, :])
        e_raw = self.temporal(windows)
        if basis_u is None:
            e_par = e_raw
            if self.heteroscedastic:
                s_par = self.log_var_par.clamp(-2.0, 3.0)
                loss = 0.5 * (torch.exp(-s_par) * (e_par.pow(2) + 1e-4) + s_par).mean()
                p_par = e_par.abs() * torch.exp(-0.5 * s_par)
            else:
                loss = 0.5 * e_par.pow(2).mean()
                p_par = e_par.abs()
            return loss, torch.zeros_like(p_par), p_par, (e_perp, e_par, e_raw)

        if self.project_temporal:
            u_proj = basis_u.detach() if self.stop_grad_u else basis_u
            e_par = (e_raw @ u_proj) @ u_proj.T
        else:
            e_par = e_raw

        if self.heteroscedastic:
            s_perp = self.log_var_perp.clamp(-2.0, 3.0)
            s_par = self.log_var_par.clamp(-2.0, 3.0)
            loss = (
                0.5 * (torch.exp(-s_perp) * (e_perp.pow(2) + 1e-4) + s_perp).mean()
                + 0.5 * (torch.exp(-s_par) * (e_par.pow(2) + 1e-4) + s_par).mean()
            )
            p_perp = e_perp.abs() * torch.exp(-0.5 * s_perp)
            p_par = e_par.abs() * torch.exp(-0.5 * s_par)
        else:
            loss = 0.5 * (e_perp.pow(2).mean() + e_par.pow(2).mean())
            p_perp = e_perp.abs()
            p_par = e_par.abs()

        return loss, p_perp, p_par, (e_perp, e_par, e_raw)


def initialize_global_eigh(model: OSTFuse, train_norm: np.ndarray):
    """Initialize Stiefel basis and centroid via eigendecomposition on training data."""
    sub = model.subspace
    if sub.rank == 0:
        return None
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
        sub.centroid.copy_(
            torch.tensor(g_mean.squeeze(0), dtype=sub.centroid.dtype, device=sub.centroid.device)
        )
        u_t = torch.tensor(u_init, dtype=torch.float32, device=sub.centroid.device)
        if sub.trainable_u:
            sub.basis.weight = u_t
        else:
            sub.basis_frozen.copy_(u_t)
    return u_init


def principal_angle_drift_fro(u_learned: np.ndarray, u_init: np.ndarray) -> float:
    """Compute ||sin Theta(U*, U_0)||_F subspace drift between orthonormal bases."""
    m = u_init.T @ u_learned
    s = np.clip(np.linalg.svd(m, compute_uv=False), 0.0, 1.0)
    return float(np.sqrt(max(0.0, float(np.sum(1.0 - s ** 2)))))
