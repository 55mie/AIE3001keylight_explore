import numpy as np

from keylight.motion import MotionEstimator


def test_quadratic_motion_fit_recovers_velocity_and_acceleration():
    estimator = MotionEstimator(history_size=8, fit_window=5)
    # d(t) = 2t^2 + 3t, so at t=0 velocity=3 and acceleration=4.
    result = None
    for i in range(6):
        t = i * 0.03
        d = 2.0 * t * t + 3.0 * t
        result = estimator._fit_derivatives(
            np.asarray([(j * 0.03) - t for j in range(i - 4, i + 1)]),
            np.asarray([2.0 * (j * 0.03) ** 2 + 3.0 * (j * 0.03) for j in range(i - 4, i + 1)]),
        ) if i >= 4 else result
    assert result is not None
    assert abs(result[0] - 3.6) < 0.2
    assert abs(result[1] - 4.0) < 0.5


def test_history_resets_on_missing_measurement_by_not_adding_fake_zero():
    from keylight.types import ZoneMeasurement
    estimator = MotionEstimator()
    zone = {"a": ZoneMeasurement("a", 2.0, 1.0, 3.0, 0.8, 0.5, 40, 50, True)}
    estimator.update(60, 1_000_000_000, 2.0, zone)
    _, _, _, _ = estimator.update(60, 1_033_000_000, None, {})
    assert len(estimator.history[60]) == 1
