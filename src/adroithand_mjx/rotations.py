"""The rotation helpers the Adroit tasks call, translated from
gymnasium_robotics/utils/rotations.py (Gymnasium-Robotics 1.4.3, MIT): the
same conventions and the same degenerate cases."""

import jax.numpy as jnp

#: rotations.py's _FLOAT_EPS and _EPS4, kept at float64's epsilon as there.
FLOAT_EPS = float(jnp.finfo(jnp.float64).eps)
EPS4 = FLOAT_EPS * 4.0


def euler2quat(euler):
    ai, aj, ak = euler[..., 2] / 2, -euler[..., 1] / 2, euler[..., 0] / 2
    si, sj, sk = jnp.sin(ai), jnp.sin(aj), jnp.sin(ak)
    ci, cj, ck = jnp.cos(ai), jnp.cos(aj), jnp.cos(ak)
    cc, cs = ci * ck, ci * sk
    sc, ss = si * ck, si * sk
    return jnp.stack(
        [cj * cc + sj * ss, cj * cs - sj * sc, -(cj * ss + sj * cc), cj * sc - sj * cs],
        axis=-1,
    )


def quat2mat(quat):
    w, x, y, z = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    norm = jnp.sum(quat * quat, axis=-1)
    s = 2.0 / norm
    X, Y, Z = x * s, y * s, z * s
    wX, wY, wZ = w * X, w * Y, w * Z
    xX, xY, xZ = x * X, x * Y, x * Z
    yY, yZ, zZ = y * Y, y * Z, z * Z
    mat = jnp.stack(
        [
            jnp.stack([1.0 - (yY + zZ), xY - wZ, xZ + wY], axis=-1),
            jnp.stack([xY + wZ, 1.0 - (xX + zZ), yZ - wX], axis=-1),
            jnp.stack([xZ - wY, yZ + wX, 1.0 - (xX + yY)], axis=-1),
        ],
        axis=-2,
    )
    return jnp.where((norm > FLOAT_EPS)[..., None, None], mat, jnp.eye(3))


def mat2euler(mat):
    cy = jnp.sqrt(mat[..., 2, 2] * mat[..., 2, 2] + mat[..., 1, 2] * mat[..., 1, 2])
    upright = cy > EPS4
    z = jnp.where(
        upright,
        -jnp.arctan2(mat[..., 0, 1], mat[..., 0, 0]),
        -jnp.arctan2(-mat[..., 1, 0], mat[..., 1, 1]),
    )
    y = -jnp.arctan2(-mat[..., 0, 2], cy)
    x = jnp.where(upright, -jnp.arctan2(mat[..., 1, 2], mat[..., 2, 2]), 0.0)
    return jnp.stack([x, y, z], axis=-1)


def quat2euler(quat):
    return mat2euler(quat2mat(quat))
