"""Where MJX's JAX step departs from C MuJoCo on Relocate (MuJoCo 3.15).

From the same states as noslip_gap.py, C (noslip off, tolerance 0) against
MJX: the gap in qvel after one step, split by states with and without
contacts, with MJX's own colliders and with gymnasium-mjx's C-rule capsule
colliders; and, at the worst state, which stage differs first.
"""

import copy
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")


import jax
import mujoco
import numpy as np

jax.config.update("jax_enable_x64", True)
from gmjx_contact import c_contacts  # noqa: E402
from mujoco import mjx  # noqa: E402
from noslip_gap import states  # noqa: E402

task_id = sys.argv[1] if len(sys.argv) > 1 else "AdroitHandRelocate-v2"
model, rows = states(task_id, 100)
m = copy.copy(model)
m.opt.tolerance = 0.0
m.opt.noslip_iterations = 0
mx = mjx.put_model(m, impl="jax")
plain_step = jax.jit(lambda d: mjx.step(mx, d))
with c_contacts():
    fixed_step = jax.jit(lambda d: mjx.step(mx, d))
    fixed_forward = jax.jit(lambda d: mjx.forward(mx, d))
plain_forward = jax.jit(lambda d: mjx.forward(mx, d))

worst = (0.0, None)
gaps = {"plain": {True: [], False: []}, "fixed": {True: [], False: []}}
for i, (qpos, qvel, ctrl, _) in enumerate(rows):
    d = mujoco.MjData(m)
    d.qpos[:], d.qvel[:], d.ctrl[:] = qpos, qvel, ctrl
    mujoco.mj_forward(m, d)
    touching = d.ncon > 0
    c = copy.copy(d)
    mujoco.mj_step(m, c)
    x = mjx.make_data(m, impl="jax").replace(qpos=qpos, qvel=qvel, ctrl=ctrl)
    for label, step in (("plain", plain_step), ("fixed", fixed_step)):
        gap = float(np.max(np.abs(np.asarray(step(x).qvel) - c.qvel)))
        gaps[label][touching].append(gap)
        if label == "fixed" and gap > worst[0]:
            worst = (gap, i)

for label, split in gaps.items():
    for touching, values in split.items():
        if values:
            print(
                f"{label:5s} contacts={touching!s:5s} n={len(values):3d}"
                f" max={max(values):.3e} median={np.median(values):.3e}"
            )

gap, i = worst
qpos, qvel, ctrl, _ = rows[i]
d = mujoco.MjData(m)
d.qpos[:], d.qvel[:], d.ctrl[:] = qpos, qvel, ctrl
mujoco.mj_forward(m, d)
x = mjx.make_data(m, impl="jax").replace(qpos=qpos, qvel=qvel, ctrl=ctrl)
f = fixed_forward(x)
print(f"\nworst state {i}: qvel gap {gap:.3e}")
for field in (
    "xpos",
    "qfrc_bias",
    "qfrc_passive",
    "qfrc_actuator",
    "qacc_smooth",
    "ten_length",
    "qfrc_constraint",
    "qacc",
):
    ours, theirs = np.asarray(getattr(f, field)), getattr(d, field)
    print(
        f"  {field:16s} {np.max(np.abs(ours - theirs)):.3e} (size {np.max(np.abs(theirs)):.3e})"
    )
print(
    f"  C: ncon={d.ncon} nefc={d.nefc}; efc types",
    dict(zip(*np.unique(d.efc_type, return_counts=True), strict=False)),
)
active = np.asarray(f._impl.contact.dist) < 0 if hasattr(f._impl, "contact") else None
contact = f._impl.contact
dist = np.asarray(contact.dist)
in_range = dist <= np.asarray(contact.includemargin)
print(f"  MJX contacts within margin: {int(in_range.sum())} of {dist.size} slots")
for k in range(d.ncon):
    cc = d.contact[k]
    match = np.nonzero(
        (np.asarray(contact.geom1) == cc.geom1)
        & (np.asarray(contact.geom2) == cc.geom2)
        & in_range
    )[0]
    if match.size == 0:
        match = np.nonzero(
            (np.asarray(contact.geom1) == cc.geom2)
            & (np.asarray(contact.geom2) == cc.geom1)
            & in_range
        )[0]
    names = (
        mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, cc.geom1),
        mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, cc.geom2),
    )
    if match.size:
        j = match[np.argmin(np.abs(dist[match] - cc.dist))]
        print(
            f"  {names}: dist C {cc.dist:.6e} MJX {dist[j]:.6e}; frame gap"
            f" {np.max(np.abs(np.asarray(contact.frame[j]).ravel() - cc.frame)):.2e};"
            f" condim C {cc.dim} MJX {int(np.asarray(contact.dim[j]))};"
            f" friction gap {np.max(np.abs(np.asarray(contact.friction[j]) - cc.friction)):.2e}"
        )
    else:
        print(f"  {names}: in C, not in MJX (dist {cc.dist:.3e})")
