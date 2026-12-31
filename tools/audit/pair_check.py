"""Contacts of each geom-type pair, MJX (JAX or Warp) against C MuJoCo, on the
Adroit models themselves (their sizes, margins and explicit pairs).

Poses: states Gymnasium-Robotics reaches under random actions, plus hand
poses drawn uniformly inside the joint ranges (fingers touching each other).
For each C contact, the MJX contact of the same geom pair nearest to it; a
C contact with none is "missing", an active MJX contact matched by no C
contact is "extra". Cylinder-on-box has no MJX JAX collider: on the JAX
physics it gets an empty stand-in so the other pairs can be checked, and is
reported as missing.

usage: python pair_check.py jax|warp [poses] [fixed] [repeated] [boxbox]
"""

import collections
import copy
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import gymnasium
import gymnasium_robotics
import jax
import jax.numpy as jnp
import mujoco
import numpy as np

jax.config.update("jax_enable_x64", "warp" not in sys.argv)  # Warp runs float32
from mujoco import mjx  # noqa: E402

gymnasium.register_envs(gymnasium_robotics)
IDS = [
    "AdroitHandDoor-v2",
    "AdroitHandHammer-v2",
    "AdroitHandPen-v2",
    "AdroitHandRelocate-v2",
]
G = mujoco.mjtGeom


def stand_in_cylinder_box():
    from mujoco.mjx._src import collision_driver
    from mujoco.mjx._src.collision_primitive import collider
    from mujoco.mjx._src.types import GeomType

    key = (GeomType.CYLINDER, GeomType.BOX)
    if key in collision_driver._COLLISION_FUNC:
        return False

    @collider(ncon=1)
    def none(_a, _b):
        return jnp.array(1e10), jnp.zeros(3), jnp.eye(3)

    collision_driver._COLLISION_FUNC[key] = none
    return True


def poses(task_id, count, seed=0):
    env = gymnasium.make(task_id)
    u = env.unwrapped
    m = u.model
    rng = np.random.default_rng(seed)
    env.reset(seed=seed)
    out = []
    for step in range(count // 2 * 3):
        env.step(rng.uniform(-1, 1, m.nu))
        if step % 3 == 0:
            out.append(u.data.qpos.copy())
    for _ in range(count - len(out)):
        qpos = m.qpos0.copy()
        for j in range(m.njnt):
            if m.jnt_limited[j] and m.jnt_type[j] in (2, 3):  # slide, hinge
                lo, hi = m.jnt_range[j]
                qpos[m.jnt_qposadr[j]] = rng.uniform(lo, hi)
        out.append(qpos)
    return copy.copy(m), out


def type_pair(m, g1, g2):
    t1, t2 = sorted((int(m.geom_type[g1]), int(m.geom_type[g2])))
    return f"{G(t1).name[7:]}-{G(t2).name[7:]}"


def mjx_contacts(impl, d):
    if impl == "warp":
        w = d._impl
        n = int(np.asarray(w.nacon).ravel()[0])
        geom = np.asarray(w.contact__geom)[:n]
        return (
            geom[:, 0],
            geom[:, 1],
            np.asarray(w.contact__dist)[:n],
            np.asarray(w.contact__pos)[:n],
            np.asarray(w.contact__frame)[:n].reshape(n, 9),
        )
    c = d._impl.contact
    g = np.asarray(c.geom)
    dist = np.asarray(c.dist)
    active = dist < np.asarray(c.includemargin)
    return (
        g[active, 0],
        g[active, 1],
        dist[active],
        np.asarray(c.pos)[active],
        np.asarray(c.frame)[active].reshape(-1, 9),
    )


def main(impl, count):
    x_dtype = jnp.float32 if impl == "warp" else jnp.float64
    stood_in = impl == "jax" and stand_in_cylinder_box()
    for task_id in IDS:
        m, qposes = poses(task_id, count)
        m.opt.noslip_iterations = 0  # contacts only; noslip is reported apart
        m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_SENSOR  # sensors apart
        mx = mjx.put_model(m, impl=impl)
        if impl == "warp" and "repeated" in sys.argv:  # the package's fix
            from adroithand_mjx.base import collide_repeated_pairs

            mx = collide_repeated_pairs(m, mx)
        if impl == "warp" and "boxbox" in sys.argv:  # Warp's box-box primitive
            flags = mx.opt.disableflags | mujoco.mjtDisableBit.mjDSBL_NATIVECCD
            mx = mx.replace(opt=mx.opt.replace(disableflags=flags))
        kwargs = {"naconmax": 512, "njmax": 2048} if impl == "warp" else {}
        if FIXED:
            from gmjx_contact import c_contacts

            with c_contacts():
                forward = jax.jit(lambda d, mx=mx: mjx.forward(mx, d))
                forward(
                    mjx.make_data(m, impl=impl).replace(qpos=jnp.asarray(qposes[0]))
                )
        else:
            forward = jax.jit(lambda d, mx=mx: mjx.forward(mx, d))
        stats = collections.defaultdict(lambda: collections.Counter())
        worst = collections.defaultdict(lambda: [0.0, 0.0, 0.0])
        for qpos in qposes:
            d = mujoco.MjData(m)
            d.qpos[:] = qpos
            mujoco.mj_forward(m, d)
            x = forward(
                mjx.make_data(m, impl=impl, **kwargs).replace(
                    qpos=jnp.asarray(qpos, dtype=x_dtype)
                )
            )
            g1, g2, dist, pos, frame = mjx_contacts(impl, x)
            used = np.zeros(len(dist), bool)
            for c in d.contact[: d.ncon]:
                key = type_pair(m, c.geom1, c.geom2)
                stats[key]["c"] += 1
                same = ((g1 == c.geom1) & (g2 == c.geom2)) | (
                    (g1 == c.geom2) & (g2 == c.geom1)
                )
                same &= ~used
                if not same.any():
                    stats[key]["missing"] += 1
                    continue
                idx = np.nonzero(same)[0]
                j = idx[np.argmin(np.linalg.norm(pos[idx] - c.pos, axis=1))]
                used[j] = True
                w = worst[key]
                w[0] = max(w[0], abs(dist[j] - c.dist))
                w[1] = max(w[1], float(np.max(np.abs(pos[j] - c.pos))))
                # The normal is the frame's first row; a flipped geom order
                # flips it, so compare up to sign.
                n_gap = min(
                    np.max(np.abs(frame[j][:3] - c.frame[:3])),
                    np.max(np.abs(frame[j][:3] + c.frame[:3])),
                )
                w[2] = max(w[2], float(n_gap))
            for j in np.nonzero(~used)[0]:
                stats[type_pair(m, g1[j], g2[j])]["extra"] += 1
        print(
            f"== {task_id} ({impl}, MuJoCo {mujoco.__version__}, {len(qposes)} poses"
            f"{'; cylinder-box stand-in' if stood_in else ''}{'; C-rule capsules' if FIXED else ''})"
        )
        for key in sorted(stats):
            s, w = stats[key], worst[key]
            print(
                f"  {key:18s} C {s['c']:5d}  missing {s['missing']:4d}  extra {s['extra']:4d}"
                f"  max |dist| {w[0]:.1e}  |pos| {w[1]:.1e}  |normal| {w[2]:.1e}",
                flush=True,
            )


FIXED = "fixed" in sys.argv
if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 200)
