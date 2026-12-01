import numpy as np
import jax.numpy as jnp

from utils.metrics import (
    masked_mse_loss,
    masked_relative_L2_error,
    masked_relative_frobenius_error,
    masked_rmse,
    relative_frobenius_error,
    rmse,
)


def test_rmse_zero_on_identical_arrays():
    x = np.zeros((2, 3, 4), dtype=np.float32)
    assert rmse(x, x) == 0.0


def test_relative_frobenius_error_zero_on_identical_arrays():
    x = np.ones((4, 4), dtype=np.float32)
    assert relative_frobenius_error(x, x) == 0.0


def test_masked_metrics_exclude_land_and_average_valid_channels():
    pred = np.array([[[[1.0, 2.0], [100.0, 200.0]]]], dtype=np.float32)
    target = np.zeros_like(pred)
    ocean_mask = np.array([[1.0, 0.0]], dtype=np.float32)

    assert float(masked_mse_loss(jnp.asarray(pred), jnp.asarray(target), ocean_mask)) == 2.5
    assert np.isclose(masked_rmse(target, pred, ocean_mask), np.sqrt(2.5))
    assert np.isclose(masked_relative_frobenius_error(pred, target, ocean_mask), 1.0)
    assert np.isclose(masked_relative_L2_error(pred, target, ocean_mask), 1.0)
