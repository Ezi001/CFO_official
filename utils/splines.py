"""Spline and derivative utilities used by CFO training."""

from __future__ import annotations

import gc
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np


def linear_spline(X, time=None):
    """Build piecewise-linear coefficients for a batch of trajectories.

    Each interval is represented as ``x(tau) = a0 + tau * a1``, where
    ``tau`` runs from 0 to 1 within the interval.

    Args:
        X: Trajectories with shape ``(B, T, ...)``; ``T`` must be at least 2.
        time: Optional strictly increasing times with shape ``(B, T)``.

    Returns:
        If ``time`` is omitted, returns ``(coefficients, start_indices)``.
        Coefficients have shape ``(B * (T - 1), 2, ...)`` and indices contain
        the start-step index for each interval, repeated for each trajectory.
        If ``time`` is supplied, returns
        ``(coefficients, start_times, end_times)`` with the times flattened
        across trajectories.

    Raises:
        ValueError: If ``X`` or ``time`` has an invalid shape, there are fewer
            than two time points, or times are not strictly increasing.
    """
    X = np.asarray(X)
    if X.ndim < 2:
        raise ValueError("Input X must have shape (B, T, ...), with T >= 2.")
    B, T = X.shape[0], X.shape[1]
    if T < 2:
        raise ValueError("Need at least two time points (T >= 2) for piecewise linear interpolation.")

    a0 = X[:, :-1, ...]
    a1 = X[:, 1:, ...] - X[:, :-1, ...]
    coefs = np.stack((a0, a1), axis=2).reshape(-1, 2, *X.shape[2:])

    if time is None:
        k = np.arange(T - 1, dtype=np.int32)
        start_ind = np.broadcast_to(k, (B, T - 1)).reshape(-1)
        return coefs, start_ind

    time = np.asarray(time, dtype=X.dtype)
    if time.shape != (B, T):
        raise ValueError(f"Shape of time must be ({B}, {T}), but got {time.shape}")
    if np.any(np.diff(time, axis=1) <= 0):
        raise ValueError("Time must be strictly monotonically increasing along the T dimension.")

    return coefs, time[:, :-1].reshape(-1), time[:, 1:].reshape(-1)


def estimate_derivatives(x: jnp.ndarray, time=None):
    """Estimate first and second derivatives at every trajectory knot.

    Interior derivatives use finite differences; endpoints use one-sided
    formulas. For fewer than three points, JAX's gradient is applied once and
    twice, regardless of ``time``. Without ``time``, samples are assumed
    uniformly spaced over [0, 1].

    Args:
        x: One trajectory with shape ``(T, ...)``.
        time: Optional sample times with shape ``(T,)``. For ``T >= 3``, the
            finite differences account for nonuniform spacing.

    Returns:
        A pair ``(dx, ddx)`` containing the estimated first and second
        derivatives, each with the same shape as ``x``.
    """
    T = x.shape[0]
    if T < 3:
        return jnp.gradient(x, axis=0), jnp.gradient(jnp.gradient(x, axis=0), axis=0)

    if time is None:
        dt = 1.0 / (T - 1)
        dx_left = (-3.0 * x[0] + 4.0 * x[1] - 1.0 * x[2]) / (2.0 * dt)
        dx_right = (3.0 * x[-1] - 4.0 * x[-2] + 1.0 * x[-3]) / (2.0 * dt)
        dx_c = (x[2:] - x[:-2]) / (2.0 * dt)
        dx = jnp.concatenate([dx_left[None], dx_c, dx_right[None]], axis=0)

        c2 = (x[2:] - 2 * x[1:-1] + x[:-2]) / (dt**2)
        ddx = jnp.concatenate([c2[0:1], c2, c2[-1:]], axis=0)
        return dx, ddx

    h = jnp.diff(time)
    h = h.reshape(h.shape + (1,) * (x.ndim - h.ndim))
    h0, h1 = h[:-1], h[1:]

    w_im1 = -h1 / (h0 * (h0 + h1))
    w_i = (h1 - h0) / (h0 * h1)
    w_ip1 = h0 / (h1 * (h0 + h1))
    dx_c = w_im1 * x[:-2] + w_i * x[1:-1] + w_ip1 * x[2:]

    h0L, h1L = h[0], h[1]
    dx_left = (-(2.0 * h0L + h1L) / (h0L * (h0L + h1L))) * x[0] + ((h0L + h1L) / (h0L * h1L)) * x[1] - (h0L / (h1L * (h0L + h1L))) * x[2]
    g0, g1 = h[-2], h[-1]
    dx_right = (g1 / (g0 * (g0 + g1))) * x[-3] - ((g0 + g1) / (g0 * g1)) * x[-2] + ((2.0 * g1 + g0) / (g1 * (g0 + g1))) * x[-1]
    dx = jnp.concatenate([dx_left[None], dx_c, dx_right[None]], axis=0)

    ddx_c = 2.0 * (((x[2:] - x[1:-1]) / h1) - ((x[1:-1] - x[:-2]) / h0)) / (h0 + h1)
    ddx_left = 2.0 * (x[0] / (h0L * (h0L + h1L)) - x[1] / (h0L * h1L) + x[2] / (h1L * (h0L + h1L)))
    ddx_right = 2.0 * (x[-3] / (g0 * (g0 + g1)) - x[-2] / (g0 * g1) + x[-1] / (g1 * (g0 + g1)))
    ddx = jnp.concatenate([ddx_left[None], ddx_c, ddx_right[None]], axis=0)
    return dx, ddx


def estimate_derivatives_high(x: jnp.ndarray, time=None):
    """Estimate trajectory derivatives using the high-order derivative path.

    When ``time`` is provided, delegates to the nonuniform-time derivative
    estimator; otherwise uses its uniform-time formulas.

    Args:
        x: One trajectory with shape ``(T, ...)``.
        time: Optional sample times with shape ``(T,)``.

    Returns:
        A pair of first and second derivative arrays, each matching ``x``'s
        shape.
    """
    if time is not None:
        return estimate_derivatives(x, time=time)
    return estimate_derivatives(x, time=None)


def eval_spline_at_times(coefs, start_time, end_time, t):
    """Evaluate piecewise quintic spline coefficients at query times.

    For each query, selects an interval, maps its time to normalized
    coordinates ``tau`` in [0, 1], and evaluates the interval polynomial.

    Args:
        coefs: Coefficients with shape ``(N, 6, ...)``, ordered from the
            constant term through the fifth-degree term.
        start_time: Start time of each interval, shape ``(N,)``.
        end_time: End time of each interval, shape ``(N,)``.
        t: Scalar or array of query times. Array queries must be broadcastable
            with the coefficient value dimensions.

    Returns:
        Spline values, with shape determined by broadcasting the query times
        against the coefficient value dimensions. A scalar query returns one
        value with shape ``coefs.shape[2:]``. Queries outside the interval
        range are evaluated at the corresponding endpoint.
    """
    coefs = np.asarray(coefs)
    st = np.asarray(start_time)
    en = np.asarray(end_time)
    t = np.asarray(t, dtype=np.float64)

    idx = np.searchsorted(st, t, side="right") - 1
    idx = np.clip(idx, 0, len(st) - 1)
    idx = np.where(t > en[-1], len(st) - 1, idx)

    tau = (t - st[idx]) / (en[idx] - st[idx])
    tau = np.clip(tau, 0.0, 1.0)

    a0 = coefs[idx, 0]
    a1 = coefs[idx, 1]
    a2 = coefs[idx, 2]
    a3 = coefs[idx, 3]
    a4 = coefs[idx, 4]
    a5 = coefs[idx, 5]
    y = (((((a5 * tau[..., None] + a4) * tau[..., None] + a3) * tau[..., None] + a2) * tau[..., None] + a1) * tau[..., None] + a0)
    return y


def quintic_spline_onesample(x: jnp.ndarray, time=None, num_point=3):
    """Compute quintic polynomial coefficients for one trajectory.

    Coefficients describe each interval as a polynomial in its normalized
    coordinate ``tau`` in [0, 1], matching the endpoint values, slopes, and
    curvatures estimated at the knots.

    Args:
        x: One trajectory with shape ``(T, ...)``; ``T`` must be at least 2.
        time: Optional knot times with shape ``(T,)``. Without it, knots are
            assumed uniformly spaced over [0, 1].
        num_point: Selects the derivative estimator: value 3 uses
            :func:`estimate_derivatives`; other values use
            :func:`estimate_derivatives_high`.

    Returns:
        Without ``time``, returns ``(coefficients, start_indices)`` with
        coefficient shape ``(T - 1, 6, ...)``. With ``time``, returns
        ``(coefficients, start_times, end_times)`` with start and end times
        shaped ``(T - 1,)``.

    Raises:
        ValueError: If ``x`` has fewer than two time points.
    """
    T = x.shape[0]
    if T < 2:
        raise ValueError("Need at least two points")

    dx, ddx = estimate_derivatives(x, time) if num_point == 3 else estimate_derivatives_high(x, time)
    x0, x1 = x[:-1], x[1:]
    dx0, dx1 = dx[:-1], dx[1:]
    ddx0, ddx1 = ddx[:-1], ddx[1:]

    if time is None:
        dt = 1.0 / (T - 1)
        a0 = x0
        a1 = dx0 * dt
        a2 = 0.5 * ddx0 * (dt**2)
        S1 = x1 - (a0 + a1 + a2)
        S2 = dx1 * dt - (a1 + 2 * a2)
        S3 = ddx1 * (dt**2) - (2 * a2)
        B_vec = jnp.stack([S1, S2, S3], axis=-1)
        M_inv = jnp.array([[10.0, -4.0, 0.5], [-15.0, 7.0, -1.0], [6.0, -3.0, 0.5]], dtype=x.dtype)
        a345 = B_vec @ M_inv.T
        coeffs = jnp.stack([a0, a1, a2, a345[..., 0], a345[..., 1], a345[..., 2]], axis=1).reshape(-1, 6, *x.shape[1:])
        start_ind = jnp.arange(T - 1, dtype=jnp.int32)
        return coeffs, start_ind

    dt = jnp.diff(time).reshape(T - 1, *(1,) * (x.ndim - 1))
    a0 = x0
    a1 = dx0 * dt
    a2 = 0.5 * ddx0 * (dt**2)
    S1 = x1 - (a0 + a1 + a2)
    S2 = dx1 * dt - (a1 + 2 * a2)
    S3 = ddx1 * (dt**2) - (2 * a2)
    B_vec = jnp.stack([S1, S2, S3], axis=-1)
    M_inv = jnp.array([[10.0, -4.0, 0.5], [-15.0, 7.0, -1.0], [6.0, -3.0, 0.5]], dtype=x.dtype)
    a345 = B_vec @ M_inv.T
    coeffs = jnp.stack([a0, a1, a2, a345[..., 0], a345[..., 1], a345[..., 2]], axis=1)
    return coeffs, time[:-1], time[1:]


@partial(jax.jit, static_argnames=("num_point",))
def quintic_spline(X, time=None, num_point=3):
    """Compute quintic spline coefficients for a batch using JAX ``vmap``.

    Args:
        X: Batch of trajectories with shape ``(B, T, ...)``.
        time: Optional per-trajectory knot times with shape ``(B, T)``.
        num_point: Derivative-estimator selector passed to
            :func:`quintic_spline_onesample`.

    Returns:
        Without ``time``, returns batched coefficients and start indices with
        shapes ``(B, T - 1, 6, ...)`` and ``(B, T - 1)``. With ``time``,
        returns coefficients with shape ``(B, T - 1, 6, ...)`` and start/end
        times with shape ``(B, T - 1)``.
    """
    spline_fn = partial(quintic_spline_onesample, num_point=num_point)
    if time is None:
        return jax.vmap(spline_fn, in_axes=0)(X)
    return jax.vmap(spline_fn, in_axes=(0, 0))(X, time)


def quintic_spline_batch(X, time=None, batch_size=64, num_point=3):
    """Compute quintic coefficients in chunks and flatten the batch/interval axes.

    This NumPy-facing wrapper divides the trajectories into chunks of at most
    ``batch_size``, computes coefficients with :func:`quintic_spline`, and
    concatenates the results. It is useful when processing the full dataset in
    one JAX call would require too much memory.

    Args:
        X: Batch of trajectories with shape ``(B, T, ...)``.
        time: Optional per-trajectory knot times with shape ``(B, T)``.
        batch_size: Maximum number of trajectories processed per chunk.
        num_point: Derivative-estimator selector passed to
            :func:`quintic_spline`.

    Returns:
        Without ``time``, returns ``(coefficients, start_indices)`` with
        shapes ``(B * (T - 1), 6, ...)`` and ``(B * (T - 1),)``. With
        ``time``, returns ``(coefficients, start_times, end_times)`` with
        corresponding flattened interval axes.
    """
    num_samples = len(X)
    if time is None:
        all_coeffs, all_inds = [], []
        for i in range(0, num_samples, batch_size):
            batch_coeffs, batch_ind = quintic_spline(jnp.array(X[i : i + batch_size]), num_point=num_point)
            all_coeffs.append(np.array(batch_coeffs).reshape(-1, *batch_coeffs.shape[2:]))
            all_inds.append(np.array(batch_ind).reshape(-1))
            gc.collect()
        return np.concatenate(all_coeffs, axis=0), np.concatenate(all_inds, axis=0)

    all_coeffs, all_starts, all_ends = [], [], []
    for i in range(0, num_samples, batch_size):
        xb = jnp.array(X[i : i + batch_size])
        tb = jnp.array(time[i : i + batch_size])
        batch_coeffs, batch_starts, batch_ends = quintic_spline(xb, time=tb, num_point=num_point)
        all_coeffs.append(np.array(batch_coeffs).reshape(-1, *batch_coeffs.shape[2:]))
        all_starts.append(np.array(batch_starts).reshape(-1))
        all_ends.append(np.array(batch_ends).reshape(-1))
        gc.collect()
    return np.concatenate(all_coeffs, axis=0), np.concatenate(all_starts, axis=0), np.concatenate(all_ends, axis=0)


__all__ = [
    "linear_spline",
    "estimate_derivatives",
    "estimate_derivatives_high",
    "eval_spline_at_times",
    "quintic_spline_onesample",
    "quintic_spline",
    "quintic_spline_batch",
]
