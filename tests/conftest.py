"""Shared oracle helpers: Gymnasium-Robotics, on MuJoCo's C library, is the
reference for every expected value in these tests."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import gymnasium
import gymnasium_robotics
import mujoco
import numpy as np

gymnasium.register_envs(gymnasium_robotics)

#: The tasks, one id each; the sparse ids load the same model and step.
DENSE_IDS = [f"AdroitHand{name}-v2" for name in ("Door", "Hammer", "Pen", "Relocate")]
SPARSE_IDS = [task_id.replace("-v2", "Sparse-v2") for task_id in DENSE_IDS]


def exact_env_state(reference):
    """get_env_state(), with Relocate's object placed where the model has it.
    Relocate's get_env_state reads the object at data.xpos, which after
    mj_step still holds the pose from before the last substep's integration,
    and set_env_state rebuilds body_pos as that minus qpos: a round trip moves
    a moving object by one substep's travel (8e-3 for a ball falling at 4 m/s;
    nothing at a reset, where it is at rest). The object's parent is the
    world, unrotated, so body_pos plus the slide joints' qpos is the pose
    set_env_state needs."""
    state = reference.get_env_state()
    if "obj_pos" in state:
        obj = reference.obj_body_id
        slides = reference.obj_translation_qpos_indices
        state["obj_pos"] = reference.model.body_pos[obj] + reference.data.qpos[slides]
    return state


def gymnasium_steps(task_id, count, seed=0, every=7):
    """count steps Gymnasium-Robotics takes under uniform random actions, one
    every `every` steps, restarting at the registry's time limit. Each is
    (state_dict, qacc_warmstart, action, observation, reward, success):
    state_dict is get_env_state() before the step, and qacc_warmstart the
    Newton warm start that step begins from."""
    env = gymnasium.make(task_id)
    reference = env.unwrapped
    random = np.random.default_rng(seed)
    env.reset(seed=seed)
    rows, steps = [], 0
    while len(rows) < count:
        action = random.uniform(-1.0, 1.0, reference.model.nu)
        state = exact_env_state(reference)
        warm = reference.data.qacc_warmstart.copy()
        observation, reward, _, truncated, info = env.step(action)
        if steps % every == every - 1:
            rows.append((state, warm, action, observation, reward, info["success"]))
        steps += 1
        if truncated:
            env.reset(seed=seed + steps)
    env.close()
    return rows


CYLINDER_ON_BOX = frozenset(
    (int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_BOX))
)


def c_spread(task_id, rows):
    """For each of gymnasium_steps' rows: how far C's own step moves when its
    convex-solver tolerance tightens from the model's (1e-6, 35 iterations)
    to 1e-12 (1000 iterations), as the largest observation difference; and
    whether a cylinder touches a box when C's step ends. Both steps start
    from the same set_env_state restore, so the restore cancels."""
    env = gymnasium.make(task_id)
    reference = env.unwrapped
    env.reset(seed=0)
    model, data = reference.model, reference.data
    observations, cylinder_on_box = [], []
    for tolerance, iterations in (
        (model.opt.ccd_tolerance, model.opt.ccd_iterations),
        (1e-12, 1000),
    ):
        model.opt.ccd_tolerance, model.opt.ccd_iterations = tolerance, iterations
        stepped = []
        for state, warm, action, *_ in rows:
            reference.set_env_state(state)
            data.qacc_warmstart[:] = warm
            stepped.append(reference.step(action)[0])
            if tolerance != 1e-12:
                pairs = {
                    frozenset(int(t) for t in model.geom_type[[c.geom1, c.geom2]])
                    for c in data.contact[: data.ncon]
                }
                cylinder_on_box.append(CYLINDER_ON_BOX in pairs)
        observations.append(np.stack(stepped))
    env.close()
    spread = np.abs(observations[1] - observations[0]).max(axis=1)
    return spread, np.array(cylinder_on_box)
