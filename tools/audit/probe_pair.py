"""One SPHERE-BOX and one CAPSULE-BOX case on Relocate: every MJX slot of the pair against C."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import jax.numpy as jnp
import mujoco
import numpy as np

jax.config.update("jax_enable_x64", True)
from mujoco import mjx  # noqa: E402
from pair_check import poses, type_pair  # noqa: E402

m, qposes = poses("AdroitHandRelocate-v2", 200)
m.opt.noslip_iterations = 0
m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_SENSOR
mx = mjx.put_model(m, impl="jax")
fwd = jax.jit(lambda d: mjx.forward(mx, d))
done = set()
for qpos in qposes:
    d = mujoco.MjData(m)
    d.qpos[:] = qpos
    mujoco.mj_forward(m, d)
    x = fwd(mjx.make_data(m, impl="jax").replace(qpos=jnp.asarray(qpos)))
    c = x._impl.contact
    g = np.asarray(c.geom)
    for k in range(d.ncon):
        cc = d.contact[k]
        key = type_pair(m, cc.geom1, cc.geom2)
        if key in done or key not in ("SPHERE-BOX", "CAPSULE-BOX"):
            continue
        done.add(key)
        sel = ((g[:, 0] == cc.geom1) & (g[:, 1] == cc.geom2)) | (
            (g[:, 0] == cc.geom2) & (g[:, 1] == cc.geom1)
        )
        print(
            key,
            "C: dist",
            cc.dist,
            "includemargin",
            cc.includemargin,
            "pos",
            cc.pos,
            "margins",
            m.geom_margin[[cc.geom1, cc.geom2]],
            "sizes",
            m.geom_size[cc.geom1],
            m.geom_size[cc.geom2],
        )
        print(
            "   C contacts of the pair:",
            [
                (round(float(e.dist), 6))
                for e in d.contact[: d.ncon]
                if {e.geom1, e.geom2} == {cc.geom1, cc.geom2}
            ],
        )
        print(
            "   MJX slots: dist",
            np.asarray(c.dist)[sel],
            "includemargin",
            np.asarray(c.includemargin)[sel],
        )
        print("   MJX pos", np.asarray(c.pos)[sel])
    if len(done) == 2:
        break
