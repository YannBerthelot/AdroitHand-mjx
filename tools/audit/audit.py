"""Audit of the Adroit models' MuJoCo features against MJX (JAX) and MuJoCo Warp.

Reads each task's model as Gymnasium-Robotics builds it (after its actuator
gain edits), lists what the model uses, asks MJX which geom pairs it will
collide, tries put_model on both physics, and runs random Gymnasium episodes
to record which geom-type pairs actually touch and how many contacts a step
needs.
"""

import collections
import json
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import gymnasium
import gymnasium_robotics
import mujoco
import numpy as np
from mujoco import mjx
from mujoco.mjx._src import collision_driver

gymnasium.register_envs(gymnasium_robotics)

IDS = [
    "AdroitHandDoor-v2",
    "AdroitHandHammer-v2",
    "AdroitHandPen-v2",
    "AdroitHandRelocate-v2",
]


def name(m, kind, i):
    return mujoco.mj_id2name(m, kind, i) or f"#{i}"


def enum_counts(values, enum):
    return dict(collections.Counter(enum(int(v)).name for v in values))


def audit(task_id, episodes, seed=0):
    env = gymnasium.make(task_id)
    u = env.unwrapped
    m, d = u.model, u.data
    G = mujoco.mjtGeom
    report = {
        "id": task_id,
        "max_episode_steps": env.spec.max_episode_steps,
        "frame_skip": u.frame_skip,
    }
    o = m.opt
    report["opt"] = {
        "timestep": o.timestep,
        "solver": mujoco.mjtSolver(o.solver).name,
        "cone": mujoco.mjtCone(o.cone).name,
        "integrator": mujoco.mjtIntegrator(o.integrator).name,
        "jacobian": mujoco.mjtJacobian(o.jacobian).name,
        "iterations": o.iterations,
        "ls_iterations": o.ls_iterations,
        "noslip_iterations": o.noslip_iterations,
        "tolerance": o.tolerance,
        "noslip_tolerance": o.noslip_tolerance,
        "disableflags": o.disableflags,
        "enableflags": o.enableflags,
        "impratio": o.impratio,
    }
    report["sizes"] = {
        "nq": m.nq,
        "nv": m.nv,
        "nu": m.nu,
        "nbody": m.nbody,
        "njnt": m.njnt,
        "ngeom": m.ngeom,
        "nsite": m.nsite,
        "nmesh": m.nmesh,
        "ntendon": m.ntendon,
        "neq": m.neq,
        "nsensor": m.nsensor,
        "npair": m.npair,
        "nexclude": m.nexclude,
        "nmocap": m.nmocap,
    }
    report["joints"] = enum_counts(m.jnt_type, mujoco.mjtJoint)
    report["joints_limited"] = int(m.jnt_limited.sum())
    report["dof_frictionloss>0"] = int((m.dof_frictionloss > 0).sum())
    report["dof_armature>0"] = int((m.dof_armature > 0).sum())
    report["dof_damping>0"] = int((m.dof_damping > 0).sum())
    report["tendons"] = {
        "wrap_types": enum_counts(m.wrap_type, mujoco.mjtWrap),
        "limited": int(m.tendon_limited.sum()),
        "names": [name(m, mujoco.mjtObj.mjOBJ_TENDON, i) for i in range(m.ntendon)],
    }
    report["equality"] = enum_counts(m.eq_type, mujoco.mjtEq)
    report["actuators"] = {
        "trn": enum_counts(m.actuator_trntype, mujoco.mjtTrn),
        "dyn": enum_counts(m.actuator_dyntype, mujoco.mjtDyn),
        "gain": enum_counts(m.actuator_gaintype, mujoco.mjtGain),
        "bias": enum_counts(m.actuator_biastype, mujoco.mjtBias),
        "ctrllimited": int(m.actuator_ctrllimited.sum()),
        "forcelimited": int(m.actuator_forcelimited.sum()),
        "gainprm0": sorted(set(np.round(m.actuator_gainprm[:, 0], 6).tolist())),
        "biasprm1": sorted(set(np.round(m.actuator_biasprm[:, 1], 6).tolist())),
    }
    report["sensors"] = [
        (name(m, mujoco.mjtObj.mjOBJ_SENSOR, i), mujoco.mjtSensor(int(t)).name)
        for i, t in enumerate(m.sensor_type)
    ]
    collidable = (m.geom_contype | m.geom_conaffinity) > 0
    report["collidable_geoms"] = enum_counts(m.geom_type[collidable], G)
    report["condim"] = dict(collections.Counter(m.geom_condim[collidable].tolist()))
    report["geom_margin>0"] = int((m.geom_margin[collidable] > 0).sum())
    report["geom_gap>0"] = int((m.geom_gap[collidable] > 0).sum())
    report["geom_priority!=0"] = int((m.geom_priority[collidable] != 0).sum())
    report["geom_solmix!=1"] = int(
        (getattr(m, "geom_solmix", np.ones(m.ngeom))[collidable] != 1).sum()
    )
    meshes = {}
    for g in np.nonzero(collidable & (m.geom_type == G.mjGEOM_MESH))[0]:
        mesh = m.geom_dataid[g]
        meshes[name(m, mujoco.mjtObj.mjOBJ_GEOM, g)] = {
            "mesh": name(m, mujoco.mjtObj.mjOBJ_MESH, mesh),
            "vert": int(m.mesh_vertnum[mesh]),
            "face": int(m.mesh_facenum[mesh]),
        }
    report["collidable_meshes"] = meshes

    # The pairs MJX's broadphase will test, grouped by geom types.
    pairs = collections.Counter()
    missing = set()
    for g1, g2, _ in collision_driver.geom_pairs(m):
        t1, t2 = sorted((int(m.geom_type[g1]), int(m.geom_type[g2])))
        key = f"{G(t1).name[7:]}-{G(t2).name[7:]}"
        pairs[key] += 1
        if not collision_driver.has_collision_fn(
            m.geom_type[g1], m.geom_type[g2]
        ) and not collision_driver.has_collision_fn(m.geom_type[g2], m.geom_type[g1]):
            missing.add(key)
    report["mjx_candidate_pairs"] = dict(pairs)
    report["mjx_pairs_without_collider"] = sorted(missing)

    for impl in ("jax", "warp"):
        try:
            mjx.put_model(m, impl=impl)
            report[f"put_model_{impl}"] = "ok"
        except Exception as error:  # the audit records every refusal
            report[f"put_model_{impl}"] = f"{type(error).__name__}: {error}"[:300]

    # Random-action episodes in Gymnasium: which pairs touch, how much room.
    touching = collections.Counter()
    touching_named = collections.Counter()
    most_con = most_efc = 0
    rng = np.random.default_rng(seed)
    for episode in range(episodes):
        env.reset(seed=seed + episode)
        for _ in range(env.spec.max_episode_steps):
            env.step(rng.uniform(-1, 1, m.nu))
            most_con, most_efc = max(most_con, d.ncon), max(most_efc, d.nefc)
            for c in d.contact[: d.ncon]:
                t1, t2 = sorted((int(m.geom_type[c.geom1]), int(m.geom_type[c.geom2])))
                touching[f"{G(t1).name[7:]}-{G(t2).name[7:]}"] += 1
                n1 = name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom1)
                n2 = name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom2)
                touching_named[" / ".join(sorted((n1, n2)))] += 1
    report["random_touching_types"] = dict(touching)
    report["random_touching_top"] = dict(touching_named.most_common(12))
    report["random_max_ncon"] = int(most_con)
    report["random_max_nefc"] = int(most_efc)
    env.close()
    return report


if __name__ == "__main__":
    episodes = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    reports = [audit(task_id, episodes) for task_id in IDS]
    print(json.dumps(reports, indent=1, default=str))
