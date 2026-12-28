"""
Losses of UMSI (arXiv 2008.02912, "Training details") and MD-SEM (CVPR 2020,
Sections 5.4 and 5.5) on maps of shape `(B, T, H, W)` with a mask `(B, 1, H, W)`.

Predictions and targets are densities over the valid pixels. KL, CC, and NSS
follow Bylinskii et al. (2018), which MD-SEM cites. Each loss returns the mean
over images and durations. UMSI does not say over which unit its binary cross
entropy averages; here it is the mean over classes and images.
"""

import torch
import torch.nn.functional as F

EPS = 1e-12


def _standardize(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Zero mean and unit variance over the valid pixels, zero elsewhere and for constant maps."""
    count = mask.sum((-2, -1), keepdim=True)
    centered = (x - (x * mask).sum((-2, -1), keepdim=True) / count) * mask
    variance = centered.square().sum((-2, -1), keepdim=True) / count
    # The square root has an infinite slope at zero, which would give NaN gradients.
    std = torch.where(variance > 0, variance, 1).sqrt()
    return centered / (std + EPS)


def cc(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Pearson correlation per map, `(B, T)`."""
    product = _standardize(a, mask) * _standardize(b, mask)
    return product.sum((-2, -1)) / mask.sum((-2, -1))


def kl(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """KL divergence of the prediction from the target per map, `(B, T)`."""
    return (mask * target * torch.log(EPS + target / (pred + EPS))).sum((-2, -1))


def nss(pred: torch.Tensor, fixations: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean standardized prediction at fixations, one value per map that has fixations."""
    fixations = fixations * mask
    count = fixations.sum((-2, -1))
    total = (_standardize(pred, mask) * fixations).sum((-2, -1))
    return total[count > 0] / count[count > 0]


def ccm(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Correlation coefficient match between adjacent durations."""
    truth = cc(target[:, :-1], target[:, 1:], mask)
    return (truth - cc(pred[:, :-1], pred[:, 1:], mask)).abs().mean()


def importance_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    logits: torch.Tensor,
    category: torch.Tensor,
) -> torch.Tensor:
    """
    UMSI: 10 KL - 3 CC + 5 binary cross entropy of the softmax class probabilities.

    The cross entropy is computed from the logits. A confident error rounds a probability
    to 1, and the gradient of the plain formula is then thousands of times too large.
    """
    onehot = F.one_hot(category, logits.shape[-1]).to(logits.dtype)
    own = torch.eye(logits.shape[-1], dtype=torch.bool, device=logits.device)
    others = torch.where(own, -torch.inf, logits[:, None]).logsumexp(-1)
    return (
        10 * kl(pred, target, mask).mean()
        - 3 * cc(pred, target, mask).mean()
        # The sigmoid of `logits - others` is the softmax of `logits`.
        + 5 * F.binary_cross_entropy_with_logits(logits - others, onehot)
    )


def multi_duration_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    fixations: torch.Tensor,
    mask: torch.Tensor,
    nss_weight: float = 1.0,
) -> torch.Tensor:
    """
    MD-SEM: 3 CCM + 10 KL - 5 CC - `nss_weight` NSS.

    The paper uses an NSS weight of 10 for SALICON-MD and 1 for CodeCharts1K.
    """
    scores = nss(pred, fixations, mask)
    return (
        3 * ccm(pred, target, mask)
        + 10 * kl(pred, target, mask).mean()
        - 5 * cc(pred, target, mask).mean()
        - nss_weight * (scores.sum() / max(len(scores), 1))  # no fixations: 0, not NaN
    )
