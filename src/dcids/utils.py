# utils.py
import logging
import sys
import random
import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- numerics (no arch change; only output clamping when *used*) ----
LOGVAR_MIN, LOGVAR_MAX = -6.0, 2.0
EPS = 1e-12


class _ShortnameFormatter(logging.Formatter):
    """Formatter that uses only the last segment of the logger name.

    Example: 'dcids.runners.train_agent' -> 'train_agent'.
    """

    def format(self, record: logging.LogRecord) -> str:
        name = getattr(record, "name", "")
        record.shortname = name.rsplit(".", 1)[-1] if name else ""
        return super().format(record)


def setup_logging(log_file: str) -> None:
    """Configure root logger to console + file (concise format, idempotent)."""
    log_path = Path(log_file)
    if not log_path.is_absolute():
        log_path = Path(os.getcwd()) / log_file
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    # remove existing handlers to avoid duplicate logs under Hydra/tqdm
    for h in list(logger.handlers):
        logger.removeHandler(h)

    # Concise, date-less format: LEVEL | module | message
    fmt = _ShortnameFormatter("%(levelname)s | %(shortname)s | %(message)s")

    console = logging.StreamHandler(stream=sys.stdout)
    console.setFormatter(fmt)
    # on Windows, ensure encoding to avoid UnicodeEncodeError
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(fmt)

    logger.addHandler(console)
    logger.addHandler(file_handler)


def set_seed(seed: int, deterministic: bool = True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        # best-effort determinism; safe for CPU and most CUDA ops
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def reparameterization_trick(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
    """z = mu + sigma * eps, with stable sigma from log_var."""
    log_var = log_var.clamp(LOGVAR_MIN, LOGVAR_MAX)
    std = torch.exp(0.5 * log_var)
    eps = torch.randn_like(std)
    return mu + std * eps


def calculate_kl_divergence(
    mu_q: torch.Tensor,
    log_var_q: torch.Tensor,
    mu_p: torch.Tensor,
    log_var_p: torch.Tensor,
    reduce: str = "mean",
) -> torch.Tensor:
    """
    KL(q || p) for diagonal Gaussians parameterized by (mu, log_var) where log_var = log(sigma^2).
    Shapes: [B, Z] -> returns:
      - 'none': per-sample KL [B]
      - 'mean': scalar mean
      - 'sum' : scalar sum
    """
    log_var_q = log_var_q.clamp(LOGVAR_MIN, LOGVAR_MAX)
    log_var_p = log_var_p.clamp(LOGVAR_MIN, LOGVAR_MAX)

    var_q = torch.exp(log_var_q)
    var_p = torch.exp(log_var_p)

    # KL = 0.5 * ( log|Σ_p|/|Σ_q| + tr(Σ_p^{-1} Σ_q) + (μ_p-μ_q)^T Σ_p^{-1} (μ_p-μ_q) - k )
    term_log = (log_var_p - log_var_q)                        # [B, Z]
    term_frac = (var_q + (mu_q - mu_p) ** 2) / (var_p + EPS)  # [B, Z]
    kl = 0.5 * (term_log + term_frac - 1.0)                   # [B, Z]
    kl = kl.sum(dim=1)                                        # [B]

    if reduce == "none":
        return kl
    if reduce == "sum":
        return kl.sum()
    return kl.mean()  # 'mean'


def calculate_kl_divergence_raw(
    mu_q: torch.Tensor,
    log_var_q: torch.Tensor,
    mu_p: torch.Tensor,
    log_var_p: torch.Tensor,
    reduce: str = "mean",
) -> torch.Tensor:
    """
    KL(q || p) for diagonal Gaussians without any clamping, as per the paper's Eq. (5).
    Shapes: [B, Z]; reduction identical to calculate_kl_divergence.
    """
    var_q = torch.exp(log_var_q)
    var_p = torch.exp(log_var_p)
    term_log = (log_var_p - log_var_q)                        # [B, Z]
    term_frac = (var_q + (mu_q - mu_p) ** 2) / (var_p + EPS)  # [B, Z]
    kl = 0.5 * (term_log + term_frac - 1.0)                   # [B, Z]
    kl = kl.sum(dim=1)                                        # [B]
    if reduce == "none":
        return kl
    if reduce == "sum":
        return kl.sum()
    return kl.mean()


def to_one_hot(indices: torch.Tensor, num_classes: int) -> torch.Tensor:
    """
    Safe one-hot:
      * accepts [B] or [B,1] integer indices
      * handles unknown = -1 by producing an all-zero row (prevents runtime error)
    """
    if indices.dim() > 1:
        indices = indices.squeeze(-1)
    indices = indices.to(dtype=torch.long)

    # mask valid classes
    valid = (indices >= 0) & (indices < num_classes)
    # replace invalid with 0 for one_hot, then zero them out
    safe_idx = indices.clone()
    safe_idx[~valid] = 0

    oh = F.one_hot(safe_idx, num_classes=num_classes).to(dtype=torch.float32)
    # make rows for invalid indices all zeros
    if (~valid).any():
        oh[~valid] = 0.0
    return oh


def soft_update_target_network(main_net: nn.Module, target_net: nn.Module, tau: float):
    """Polyak averaging: θ_target ← τ θ + (1-τ) θ_target."""
    with torch.no_grad():
        for tp, p in zip(target_net.parameters(), main_net.parameters()):
            tp.data.mul_(1.0 - tau).add_(p.data, alpha=tau)


def get_device(prefer: Optional[str] = None) -> torch.device:
    """
    Returns best device and logs it. `prefer="cuda"` can be passed to hint usage.
    """
    if prefer == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.getLogger(__name__).info(f"Using device: {device}")
    return device
