"""The rotation helpers the tasks call are Gymnasium-Robotics'.

Contract (gymnasium_robotics/utils/rotations.py): euler2quat and quat2euler
return Gymnasium-Robotics' values for the same input, in the same component
order and sign convention, and quat2mat gives the identity for a zero
quaternion. The oracle is gymnasium_robotics.utils.rotations itself. The
tasks run in float32 (MuJoCo Warp's precision), so the comparison is in
float32: a few units in the last place of values of size 1.
"""

import jax.numpy as jnp
import numpy as np
from gymnasium_robotics.utils import rotations as reference

from adroithand_mjx import rotations

TOLERANCE = 1e-6


def random_eulers(count):
    random = np.random.default_rng(0)
    # Pitch away from +-pi/2: there the float64 oracle and float32 take
    # different branches of mat2euler's gimbal-lock test (docs/differences.md).
    return np.stack(
        [
            random.uniform(-np.pi, np.pi, count),
            random.uniform(-np.pi / 2 + 0.1, np.pi / 2 - 0.1, count),
            random.uniform(-np.pi, np.pi, count),
        ],
        axis=-1,
    )


def test_euler2quat_gives_gymnasium_robotics_quaternion():
    """Catches a swapped component or a flipped sign (Pen's target turns the
    wrong way)."""
    eulers = random_eulers(200)
    ours = np.asarray(rotations.euler2quat(jnp.asarray(eulers, jnp.float32)))
    np.testing.assert_allclose(
        ours, reference.euler2quat(eulers), atol=TOLERANCE, rtol=0
    )


def test_quat2euler_gives_gymnasium_robotics_angles():
    """Catches a wrong axis order (Hammer's observation reads the hammer's
    Euler angles)."""
    quats = reference.euler2quat(random_eulers(200))
    ours = np.asarray(rotations.quat2euler(jnp.asarray(quats, jnp.float32)))
    np.testing.assert_allclose(
        ours, reference.quat2euler(quats), atol=TOLERANCE, rtol=0
    )


def test_zero_quaternion_is_the_identity_rotation():
    """Catches a division by the zero norm (NaN instead of the identity)."""
    ours = np.asarray(rotations.quat2mat(jnp.zeros(4)))
    np.testing.assert_array_equal(ours, reference.quat2mat(np.zeros(4)))
