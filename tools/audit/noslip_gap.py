"""How much the noslip pass moves one Adroit step, and whether MJX's JAX
physics matches C MuJoCo with or without it.

From states Gymnasium-Robotics reaches under random actions, one physics step
(mj_step) in C MuJoCo with the model's noslip_iterations (20), against C with
noslip off; and, where MJX's JAX physics loads the model, MJX's step against
both. Newton's tolerance is 0 on the C side (MuJoCo >= 3.11 stops at
opt.tolerance, MJX solves on), so a C-vs-MJX gap is not the solver's stop.
"""

import copy
import json
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import gymnasium
import gymnasium_robotics
import jax
import mujoco
import numpy as np

jax.config.update("jax_enable_x64", True)
from mujoco import mjx  # noqa: E402

gymnasium.register_envs(gymnasium_robotics)
IDS = [
    "AdroitHandDoor-v2",
    "AdroitHandHammer-v2",
    "AdroitHandPen-v2",
    "AdroitHandRelocate-v2",
]


def states(task_id, count, seed=0):
    """(model, qpos, qvel, ctrl, act) of count states Gymnasium reaches
    under random actions, each with the next control it applies."""
    env = gymnasium.make(task_id)
    u = env.unwrapped
    rng = np.random.default_rng(seed)
    env.reset(seed=seed)
    rows, steps = [], 0
    while len(rows) < count:
        action = rng.uniform(-1, 1, u.model.nu)
        ctrl = u.act_mean + np.clip(action, -1, 1) * u.act_rng
        if steps % 7 == 3:  # spread over the episode
            rows.append(
                (u.data.qpos.copy(), u.data.qvel.copy(), ctrl.copy(), u.data.ncon)
            )
        env.step(action)
        steps += 1
        if steps % env.spec.max_episode_steps == 0:
            env.reset(seed=seed + steps)
    return u.model, rows


def c_step(model, qpos, qvel, ctrl, noslip):
    m = copy.copy(model)
    m.opt.tolerance = 0.0
    m.opt.noslip_iterations = model.opt.noslip_iterations if noslip else 0
    d = mujoco.MjData(m)
    d.qpos[:], d.qvel[:], d.ctrl[:] = qpos, qvel, ctrl
    mujoco.mj_step(m, d)
    return d.qpos.copy(), d.qvel.copy()


def main(count):
    out = {}
    for task_id in IDS:
        model, rows = states(task_id, count)
        try:
            mx = mjx.put_model(model, impl="jax")
            step = jax.jit(lambda d, mx=mx: mjx.step(mx, d))
        except NotImplementedError as error:
            mx, step = None, str(error)
        gaps = {
            "noslip_vs_none_qvel": [],
            "mjx_vs_c_noslip_qvel": [],
            "mjx_vs_c_none_qvel": [],
            "ncon": [],
        }
        for qpos, qvel, ctrl, ncon in rows:
            _q1, v1 = c_step(model, qpos, qvel, ctrl, noslip=True)
            _q0, v0 = c_step(model, qpos, qvel, ctrl, noslip=False)
            gaps["noslip_vs_none_qvel"].append(float(np.max(np.abs(v1 - v0))))
            gaps["ncon"].append(int(ncon))
            if mx is not None:
                d = mjx.make_data(model, impl="jax")
                d = d.replace(qpos=qpos, qvel=qvel, ctrl=ctrl)
                vx = np.asarray(step(d).qvel)
                gaps["mjx_vs_c_noslip_qvel"].append(float(np.max(np.abs(vx - v1))))
                gaps["mjx_vs_c_none_qvel"].append(float(np.max(np.abs(vx - v0))))
        summary = {
            k: (None if not v else {"max": max(v), "median": float(np.median(v))})
            for k, v in gaps.items()
            if k != "ncon"
        }
        summary["states"] = len(rows)
        summary["states_with_contacts"] = int(sum(n > 0 for n in gaps["ncon"]))
        if mx is None:
            summary["mjx"] = step
        out[task_id] = summary
        print(task_id, json.dumps(summary), flush=True)
    return out


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100)
