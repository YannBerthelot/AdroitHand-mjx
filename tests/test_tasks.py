"""Gymnasium-Robotics' Adroit Hand tasks on MuJoCo Warp.

Contract (Gymnasium-Robotics 1.4.3: its registry and adroit_<task>.py; the
oracle is Gymnasium-Robotics itself, on MuJoCo's C library):

- every Adroit v2 id, dense and sparse, carries the registry's time limit;
  make refuses an unknown id, and refuses the JAX physics, which departs
  from C MuJoCo on these models (docs/feature-audit.md);
- one step from any state Gymnasium-Robotics reaches gives its observation,
  reward and success flag, with environments stepped side by side (vmap),
  wherever C's own step is settled: C's step moves by at most C_SETTLED when
  C's convex-solver tolerance tightens to 1e-12 (owner's decision; the
  statistical checks cover the other states, docs/differences.md);
- a reset gives the observation and geom poses that Gymnasium-Robotics'
  reset gives for the same drawn model;
- the reset's draws follow the uniform distributions of each reset_model.
"""

import gymnasium
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gymnasium_robotics.utils import rotations as reference_rotations

from conftest import DENSE_IDS, SPARSE_IDS, c_spread, gymnasium_steps
from adroithand_mjx import TASKS, make

# MuJoCo Warp runs in float32: 7 digits on values of order 1 to 100 (Hammer's
# dense reward reaches 100), and the contact and noslip solvers stop on their
# tolerances. A wrong weight, a stale state or a missed clip moves values by
# far more.
ONE_STEP_TOLERANCE = 1e-3
# C's convex solver (cylinder pairs) stops at its tolerance, so on some
# states C's own step is uncertain by up to 1.2e-2 (Pen). A state counts as
# settled when C moves by at most this, three orders below the float32
# tolerance, between its model tolerance and 1e-12.
C_SETTLED = 1e-6
# Owner's decision, 2026-12-27: Warp's float32 GJK slides a cylinder's rim
# contact on a large box by up to 1.35e-4 (C: 3.5e-7), which takes two
# settled Pen states (pen on the table) past the tolerance
# (docs/differences.md). Only that failure is expected, and strictly: a Pen
# run that passes fails, so the exception gets removed.
PEN_FLOAT32_GJK = (
    "Warp's float32 GJK slides the pen's rim contact on the table"
    " (docs/differences.md, Pen's one-step gap)"
)
# A reset is kinematics only: float32 rounding of positions of order 1.
RESET_TOLERANCE = 1e-5
STATES = 100


def test_every_adroit_id_carries_the_registry_time_limit():
    """Catches a wrong time limit (D4RL's pen used 100 steps, Gymnasium-
    Robotics registers 200) or a sparse id stepping the dense reward."""
    ids = sorted(
        i
        for i in gymnasium.registry
        if i.startswith("AdroitHand") and i.endswith("-v2")
    )
    assert sorted(TASKS) == ids
    for task_id in ids:
        spec = gymnasium.spec(task_id)
        task = make(task_id)
        assert task.episode_length == spec.max_episode_steps
        assert task.sparse_reward == (spec.kwargs["reward_type"] == "sparse")


def test_unknown_id_is_refused():
    with pytest.raises(ValueError, match="No Adroit task"):
        make("AdroitHandDoor-v1")


def test_jax_physics_is_refused():
    """Catches the JAX physics running silently without the models' noslip
    pass and margin contacts."""
    with pytest.raises(NotImplementedError, match="noslip"):
        make("AdroitHandRelocate-v2", physics="jax")


def env_state_of(task_id, task, state):
    """Gymnasium-Robotics' get_env_state dictionary for our state."""
    model, fields, data = task.mj_model, state.info["model"], state.data
    as_f64 = lambda x: np.asarray(x, dtype=np.float64)  # noqa: E731
    state_dict = {"qpos": as_f64(data.qpos), "qvel": as_f64(data.qvel)}
    if "Door" in task_id:
        state_dict["door_body_pos"] = as_f64(fields["body_pos"][model.body("frame").id])
    elif "Hammer" in task_id:
        state_dict["board_pos"] = as_f64(
            fields["body_pos"][model.body("nail_board").id]
        )
    elif "Pen" in task_id:
        state_dict["desired_orien"] = as_f64(
            fields["body_quat"][model.body("target").id]
        )
    else:
        state_dict["obj_pos"] = as_f64(data.xpos[model.body("Object").id])
        state_dict["target_pos"] = as_f64(fields["site_pos"][model.site("target").id])
    return state_dict


@pytest.mark.medium
@pytest.mark.parametrize("task_id", DENSE_IDS + SPARSE_IDS)
def test_one_step_gives_gymnasium_robotics_step(task_id):
    """Catches a wrong reward term, observation slice, action scaling, a
    model field not drawn per environment, or a missing actuator edit."""
    task = make(task_id)
    rows = gymnasium_steps(task_id, STATES)
    states = jax.tree.map(
        lambda *x: jnp.asarray(np.stack(x), jnp.float32), *[r[0] for r in rows]
    )
    start = jax.jit(task.reset)(jax.random.key(0))
    state = jax.jit(jax.vmap(task.set_env_state, in_axes=(None, 0)))(start, states)
    # The step starts from the Newton warm start Gymnasium-Robotics' step had.
    warm = jnp.asarray(np.stack([r[1] for r in rows]), jnp.float32)
    state = state.replace(data=state.data.replace(qacc_warmstart=warm))
    actions = jnp.asarray(np.stack([r[2] for r in rows]), jnp.float32)
    stepped = jax.jit(jax.vmap(task.step))(state, actions)

    observation_gap = np.abs(np.asarray(stepped.obs) - np.stack([r[3] for r in rows]))
    reward_gap = np.abs(np.asarray(stepped.reward) - np.array([r[4] for r in rows]))
    spread, cylinder_on_box = c_spread(task_id, rows)
    settled = spread <= C_SETTLED
    print(
        f"{task_id}: largest gap where C is settled, observation"
        f" {observation_gap[settled].max():.2e}, reward {reward_gap[settled].max():.2e};"
        f" {int((~settled).sum())} unsettled states, largest gap overall"
        f" {observation_gap.max():.2e}"
    )
    # The exemption stays the exception: past half the states left out, the
    # check would no longer test the step.
    assert settled.sum() >= STATES // 2
    assert reward_gap[settled].max() < ONE_STEP_TOLERANCE
    success = np.asarray(stepped.metrics["success"]).astype(bool)
    np.testing.assert_array_equal(
        success[settled], np.array([r[5] for r in rows])[settled]
    )
    failing = settled & (observation_gap.max(axis=1) >= ONE_STEP_TOLERANCE)
    if "Pen" in task_id:
        if not failing.any():
            pytest.fail(
                f"no longer expected to fail ({PEN_FLOAT32_GJK}): drop the exception"
            )
        if cylinder_on_box[failing].all():
            pytest.xfail(PEN_FLOAT32_GJK)
    assert not failing.any(), (
        f"states {np.nonzero(failing)[0].tolist()} over the tolerance"
    )


@pytest.mark.medium
@pytest.mark.parametrize("task_id", DENSE_IDS)
def test_reset_gives_gymnasium_robotics_reset_for_the_same_draw(task_id):
    """Catches a reset that collides where the model first put a moved body
    (MuJoCo Warp keeps world-welded geoms' poses from make_data), or a first
    observation built from a stale state."""
    task = make(task_id)
    reset = jax.jit(jax.vmap(task.reset))
    states = reset(jax.random.split(jax.random.key(0), 5))
    env = gymnasium.make(task_id)
    for world in range(5):
        # One world's arrays (MuJoCo Warp's contact buffers are shared by
        # all worlds, so the state as a whole has no per-world slice).
        state = states.replace(
            obs=states.obs[world],
            info=jax.tree.map(lambda x, w=world: x[w], states.info),
            data=states.data.replace(
                **{
                    k: getattr(states.data, k)[world]
                    for k in ("qpos", "qvel", "xpos", "geom_xpos")
                }
            ),
        )
        observation, _ = env.reset(
            seed=world,
            options={"initial_state_dict": env_state_of(task_id, task, state)},
        )
        np.testing.assert_allclose(state.obs, observation, atol=RESET_TOLERANCE, rtol=0)
        np.testing.assert_allclose(
            state.data.geom_xpos,
            env.unwrapped.data.geom_xpos,
            atol=RESET_TOLERANCE,
            rtol=0,
        )


#: Each reset_model's draws: (field, object kind, name, index, low, high).
DRAWS = {
    "AdroitHandDoor-v2": [
        ("body_pos", "body", "frame", 0, -0.3, -0.2),
        ("body_pos", "body", "frame", 1, 0.25, 0.35),
        ("body_pos", "body", "frame", 2, 0.252, 0.35),
    ],
    "AdroitHandHammer-v2": [("body_pos", "body", "nail_board", 2, 0.1, 0.25)],
    "AdroitHandRelocate-v2": [
        ("body_pos", "body", "Object", 0, -0.15, 0.15),
        ("body_pos", "body", "Object", 1, -0.15, 0.3),
        ("site_pos", "site", "target", 0, -0.2, 0.2),
        ("site_pos", "site", "target", 1, -0.2, 0.2),
        ("site_pos", "site", "target", 2, 0.15, 0.35),
    ],
}
WORLDS = 512


def assert_uniform(values, low, high):
    """values look like WORLDS draws of U(low, high): inside the bounds, and
    mean and variance within 4 standard errors of the distribution's."""
    width = high - low
    assert values.min() >= low and values.max() <= high
    assert abs(values.mean() - (low + high) / 2) < 4 * width / np.sqrt(12 * WORLDS)
    # The sample variance's standard error: sqrt((mu4 - sigma^4) / n), with
    # mu4 = width^4 / 80 and sigma^2 = width^2 / 12 for a uniform.
    error = width**2 * np.sqrt(1 / 80 - 1 / 144) / np.sqrt(WORLDS)
    assert abs(values.var() - width**2 / 12) < 4 * error


@pytest.mark.medium
@pytest.mark.parametrize("task_id", DENSE_IDS)
def test_reset_draws_follow_reset_model_distributions(task_id):
    """Catches a wrong bound, a draw shared by every environment, or a
    coordinate drawn into the wrong axis."""
    task = make(task_id)
    states = jax.jit(jax.vmap(task.reset))(jax.random.split(jax.random.key(1), WORLDS))
    fields = {k: np.asarray(v) for k, v in states.info["model"].items()}
    if "Pen" in task_id:
        quat = fields["body_quat"][:, task.mj_model.body("target").id].astype(
            np.float64
        )
        euler = reference_rotations.quat2euler(quat)
        assert_uniform(euler[:, 0], -1, 1)
        assert_uniform(euler[:, 1], -1, 1)
        np.testing.assert_allclose(euler[:, 2], 0.0, atol=1e-6)
        return
    for field, kind, name, index, low, high in DRAWS[task_id]:
        object_id = getattr(task.mj_model, kind)(name).id
        assert_uniform(fields[field][:, object_id, index], low, high)
