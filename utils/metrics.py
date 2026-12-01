"""Error metrics used in training and evaluation."""

import jax.numpy as jnp
import numpy as np


def _broadcast_mask(mask: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Broadcast a spatial mask over batch/time and channel dimensions."""
    mask = np.asarray(mask, dtype=values.dtype)
    if mask.ndim == 2 and values.ndim >= 4:
        mask = mask.reshape((1,) * (values.ndim - 3) + mask.shape + (1,))
    try:
        mask = np.broadcast_to(mask, values.shape)
    except ValueError as exc:
        raise ValueError(
            f"Mask shape {np.shape(mask)} is not broadcastable to values shape {values.shape}."
        ) from exc
    if not np.all(np.isfinite(mask)) or np.any(mask < 0):
        raise ValueError("Mask weights must be finite and nonnegative.")
    if not np.any(mask > 0):
        raise ValueError("Mask must include at least one valid element.")
    return mask


def masked_mse_loss(pred, target, ocean_mask):
    """Compute JAX-compatible MSE over valid spatial mask elements only.

    Args:
        pred: Predictions with shape ``(B, H, W, C)``.
        target: Targets with the same shape as ``pred``.
        ocean_mask: Nonnegative weights with shape ``(H, W)``; 1 denotes
            ocean and 0 denotes land. Other broadcastable mask shapes are
            also accepted.

    Returns:
        The weighted squared error sum divided by the sum of broadcast mask
        weights, including batch and channel dimensions.
    """
    pred = jnp.asarray(pred)
    target = jnp.asarray(target)
    if pred.shape != target.shape:
        raise ValueError(f"`pred` and `target` shapes differ: {pred.shape} != {target.shape}.")

    mask = jnp.asarray(ocean_mask, dtype=pred.dtype)
    if mask.ndim == 2 and pred.ndim >= 4:
        mask = jnp.reshape(mask, (1,) * (pred.ndim - 3) + mask.shape + (1,))
    mask = jnp.broadcast_to(mask, pred.shape)

    denominator = jnp.sum(mask)
    numerator = jnp.sum(jnp.square(pred - target) * mask)
    return jnp.where(denominator > 0, numerator / denominator, jnp.nan)


def masked_relative_frobenius_error(
    A: np.ndarray,
    B: np.ndarray,
    ocean_mask: np.ndarray
) -> float:
    """Compute relative Frobenius error over valid mask elements.

    ``ocean_mask`` is treated as a nonnegative weight, broadcast over batch,
    time, and channels. For a binary mask, land values are excluded.
    """
    A = np.asarray(A)
    B = np.asarray(B)
    if A.shape != B.shape:
        raise ValueError(f"`A` and `B` shapes differ: {A.shape} != {B.shape}.")
    mask = _broadcast_mask(ocean_mask, A)

    err = np.sqrt(np.sum(np.square(A - B) * mask))
    ref = np.sqrt(np.sum(np.square(A) * mask))
    if ref == 0:
        return float("nan")
    return float(err / ref)


def relative_frobenius_error(A: np.ndarray, B: np.ndarray) -> float:
    """Relative Frobenius norm error between A and B."""
    err = np.linalg.norm(A - B)
    ref = np.linalg.norm(A)
    return float(err / ref)

def masked_relative_L2_error(
    gt: np.ndarray,
    pred: np.ndarray,
    ocean_mask: np.ndarray,
    eps: float = 1e-8,
) -> np.ndarray:
    """Return mean per-sample relative L2 error over valid mask elements."""
    gt = np.asarray(gt)
    pred = np.asarray(pred)
    if gt.shape != pred.shape:
        raise ValueError(f"`gt` and `pred` shapes differ: {gt.shape} != {pred.shape}.")
    mask = _broadcast_mask(ocean_mask, gt)
    axes = tuple(range(1, gt.ndim))
    valid_count = np.sum(mask, axis=axes)
    err = np.sqrt(np.sum((gt - pred) ** 2 * mask, axis=axes) / valid_count)
    den = np.sqrt(np.sum(gt**2 * mask, axis=axes) / valid_count) + eps
    rel = err / den
    return np.mean(rel, axis=0)

def relative_L2_error(gt: np.ndarray, pred: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Mean and max relative RMSE over spatial dims."""
    axes = tuple(range(1, gt.ndim))
    err = np.sqrt(np.mean((gt - pred) ** 2, axis=axes))
    den = np.sqrt(np.mean(gt**2, axis=axes)) + eps
    rel = err / den
    return np.mean(rel, axis=0)

def masked_relative_L2_error_all_steps(
    gt: np.ndarray,
    pred: np.ndarray,
    ocean_mask: np.ndarray,
    eps: float = 1e-8,
    keep_channel: bool = False,
) -> np.ndarray:
    """Return per-step relative L2 error averaged over the batch.

    Spatial dimensions are reduced using ``ocean_mask``. Set
    ``keep_channel=True`` to retain a separate error for each channel.
    """
    gt = np.asarray(gt)
    pred = np.asarray(pred)
    if gt.shape != pred.shape:
        raise ValueError(f"`gt` and `pred` shapes differ: {gt.shape} != {pred.shape}.")
    mask = _broadcast_mask(ocean_mask, gt)
    if keep_channel:
        axes = tuple(range(2, gt.ndim - 1))
    else:
        axes = tuple(range(2, gt.ndim))
    valid_count = np.sum(mask, axis=axes)
    err = np.sqrt(np.sum((gt - pred) ** 2 * mask, axis=axes) / valid_count)
    den = np.sqrt(np.sum(gt**2 * mask, axis=axes) / valid_count) + eps
    return np.mean(err / den, axis=0)

def relative_L2_error_all_steps(
    gt: np.ndarray,
    pred: np.ndarray,
    eps: float = 1e-8,
    keep_channel: bool = False,
) -> np.ndarray:
    """Per-step mean relative RMSE (optionally per channel)."""
    if keep_channel:
        axes = tuple(range(2, gt.ndim - 1))
    else:
        axes = tuple(range(2, gt.ndim))
    err = np.sqrt(np.mean((gt - pred) ** 2, axis=axes))
    den = np.sqrt(np.mean(gt**2, axis=axes)) + eps
    return np.mean(err / den, axis=0)

def masked_rmse(gt: np.ndarray, pred: np.ndarray, ocean_mask: np.ndarray) -> float:
    """Compute RMSE over valid mask elements only."""
    gt = np.asarray(gt)
    pred = np.asarray(pred)
    if gt.shape != pred.shape:
        raise ValueError(f"`gt` and `pred` shapes differ: {gt.shape} != {pred.shape}.")
    mask = _broadcast_mask(ocean_mask, gt)
    return float(np.sqrt(np.sum(np.square(gt - pred) * mask) / np.sum(mask)))


def rmse(gt: np.ndarray, pred: np.ndarray) -> float:
    error_images = gt - pred
    root_mean_square_error = np.sqrt(np.mean(np.square(error_images)))
    return float(root_mean_square_error)
