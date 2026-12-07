"""
Networks of the gated hybrid (plan: "Residual net", "DeepSets fallback").

Both take LED tokens (features.led_tokens), a mask of detected LEDs and global features,
and predict a 3D mean plus a log-variance per axis.

  ResidualNet  : two-layer set transformer over tokens anchored at a healthy physics fix;
                 output delta = cap * tanh(u), metres, so it can never move a fix more than
                 `cap` per axis (default 15 cm).
  FallbackNet  : DeepSets (shared encoder, masked mean + max pooling) over tokens anchored at
                 the brightest detected LED; output = offset in units of the LED spacing s.
"""
import torch
from torch import nn

from features import TOKEN_DIM, GLOBAL_DIM, QUALITY_DIM


def masked_mean_max(h, mask):
    """h (B, N, D), mask (B, N) bool -> (B, 2D). Rows with no valid token pool to zeros."""
    m = mask.unsqueeze(-1).to(h.dtype)
    cnt = m.sum(1).clamp(min=1.0)
    mean = (h * m).sum(1) / cnt
    mx = h.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(1).values
    mx = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))
    return torch.cat([mean, mx], dim=1)


def mlp(sizes, last_act=False):
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2 or last_act:
            layers.append(nn.GELU())
    return nn.Sequential(*layers)


class SetEncoder(nn.Module):
    """Token encoder + optional self-attention + masked mean/max pooling. Permutation invariant."""

    def __init__(self, f_tok=TOKEN_DIM, width=64, attention_layers=2, heads=4, phi_layers=2):
        super().__init__()
        self.phi = mlp([f_tok] + [width] * phi_layers)
        self.attn = None
        if attention_layers:
            layer = nn.TransformerEncoderLayer(width, heads, dim_feedforward=2 * width, dropout=0.0,
                                               activation="gelu", batch_first=True, norm_first=True)
            self.attn = nn.TransformerEncoder(layer, attention_layers, enable_nested_tensor=False)
        self.out_dim = 2 * width

    def forward(self, tok, mask):
        h = self.phi(tok)
        if self.attn is not None:
            # a row with no detected LED would make attention return NaN: let it attend to all tokens
            pad = ~mask
            pad = pad & mask.any(1, keepdim=True)
            h = self.attn(h, src_key_padding_mask=pad)
        return masked_mean_max(h, mask)


class ResidualNet(nn.Module):
    def __init__(self, width=64, attention_layers=2, cap_m=0.15):
        super().__init__()
        self.enc = SetEncoder(width=width, attention_layers=attention_layers)
        self.head = mlp([self.enc.out_dim + GLOBAL_DIM + QUALITY_DIM, 128, 128, 6])
        self.cap_m = cap_m

    def forward(self, tok, mask, glob, quality):
        o = self.head(torch.cat([self.enc(tok, mask), glob, quality], dim=1))
        delta = self.cap_m * torch.tanh(o[:, :3])
        return delta, o[:, 3:].clamp(-20, 5)            # metres, log variance (m^2)


class FallbackNet(nn.Module):
    def __init__(self, width=128, attention_layers=0):
        super().__init__()
        self.enc = SetEncoder(width=width, attention_layers=attention_layers, phi_layers=3)
        self.head = mlp([self.enc.out_dim + GLOBAL_DIM, 128, 128, 6])

    def forward(self, tok, mask, glob):
        o = self.head(torch.cat([self.enc(tok, mask), glob], dim=1))
        return o[:, :3], o[:, 3:].clamp(-20, 5)          # offset in units of s, log variance (s^2)


def beta_nll_loss(mu, logvar, y, beta=0.5, axis_weight=(1.0, 1.0, 0.5)):
    """Gaussian NLL weighted by stop-grad(var^beta) (Seitzer et al. 2022), per-axis weights."""
    var = logvar.exp()
    nll = 0.5 * (logvar + (y - mu) ** 2 / var)
    w = torch.as_tensor(axis_weight, dtype=mu.dtype, device=mu.device)
    return (nll * var.detach() ** beta * w).mean()


def xy_huber(mu, y, beta_m):
    return nn.functional.smooth_l1_loss(mu[:, :2], y[:, :2], beta=beta_m)


def n_params(model):
    return sum(p.numel() for p in model.parameters())
