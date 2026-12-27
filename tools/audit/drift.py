"""Check 4: how far MuJoCo Warp's trajectories drift from C MuJoCo's.

Both sides start from the same Gymnasium-Robotics reset (carried over with
set_env_state and C's Newton warm start) and take the same uniform random
actions for a whole episode. Each step records the largest qpos gap and
whether each side holds a contact at the step's last substep. Warp runs in
float32, so a 1e-9 bound cannot hold on Warp; the report has no pass/fail
(owner's decision, 2026-12-27). The 1e-9 bound waits for the JAX port in
float64.

usage: uv run python tools/audit/drift.py [starts]
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import gymnasium
import gymnasium_robotics
import jax
import jax.numpy as jnp
import numpy as np

import adroithand_mjx as adroit

sys.path.insert(0, str(Path(__file__).parents[2] / "tests"))
from conftest import DENSE_IDS, exact_env_state

gymnasium.register_envs(gymnasium_robotics)
STARTS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
MARKS = (1, 10, 50, 100, 200)
NOISE = 1e-6  # below this a gap is float32 rounding, too small for a growth ratio
KICK = 1e-7


def c_episode(env, seed, actions, start=None, tight=False):
    """C's episode from the reset at seed, or from `start` (a state and warm
    start set over that reset), at the model's convex-solver tolerance or at
    1e-12 (1000 iterations)."""
    reference = env.unwrapped
    env.reset(seed=seed)
    if start is not None:
        reference.set_env_state(start[0])
        reference.data.qacc_warmstart[:] = start[1]
    first = (exact_env_state(reference), reference.data.qacc_warmstart.copy())
    opt = reference.model.opt
    kept = opt.ccd_tolerance, opt.ccd_iterations
    if tight:
        opt.ccd_tolerance, opt.ccd_iterations = 1e-12, 1000
    qpos, contact = [], []
    for action in actions:
        env.step(action)
        qpos.append(reference.data.qpos.copy())
        contact.append(reference.data.ncon > 0)
    opt.ccd_tolerance, opt.ccd_iterations = kept
    return first, np.array(qpos), np.array(contact)


def warp_rollout(task):
    def roll(state, actions):
        def step(state, action):
            state = task.step(state, action)
            return state, (state.data.qpos, state.data._impl.nacon.ravel()[0] > 0)

        return jax.lax.scan(step, state, actions)[1]

    def run(start, state_dict, warm, actions):
        state = task.set_env_state(start, state_dict)
        state = state.replace(data=state.data.replace(qacc_warmstart=warm))
        return roll(state, actions)

    return jax.jit(run)


def kicked(state_dict, seed):
    """state_dict with qpos moved by 1e-7 (normal, per coordinate): the size of
    float32 rounding, to show how far chaos alone carries such a difference."""
    qpos = state_dict["qpos"] + KICK * np.random.default_rng(seed).standard_normal(
        state_dict["qpos"].shape
    )
    return {**state_dict, "qpos": qpos}


def row(task_id, gaps, quiet, length):
    gaps, quiet = np.array(gaps), np.array(quiet)
    # Growth over contact-free steps: both sides free of contacts at both ends.
    free = quiet[:, 1:] & quiet[:, :-1] & (gaps[:, :-1] > NOISE)
    ratios = (gaps[:, 1:] / np.maximum(gaps[:, :-1], NOISE))[free]
    past = [int(np.argmax(g > 1e-3)) + 1 for g in gaps if (g > 1e-3).any()]
    cells = " | ".join(
        f"{np.median(gaps[:, m - 1]):.1e} ({gaps[:, m - 1].max():.1e})"
        for m in MARKS
        if m <= length
    )
    growth = f"{np.median(ratios):.3f} ({ratios.size})" if ratios.size else "none"
    first = f"{int(np.median(past))}" if past else "-"
    return (
        f"| {task_id} | {1 - quiet.mean():.2f} | {cells} | {growth} |"
        f" {len(past)} of {len(gaps)}, median step {first} |"
    )


RUNS = ("Warp", "C from a start moved by 1e-7", "C at tolerance 1e-12")


def report(task_id):
    """One row per run: each run's qpos gap from C at the model's settings."""
    env, task = gymnasium.make(task_id), adroit.make(task_id)
    run, start = warp_rollout(task), jax.jit(task.reset)(jax.random.key(0))
    actions = np.random.default_rng(0).uniform(
        -1.0, 1.0, (STARTS, task.episode_length, task.action_size)
    )
    gaps = {name: [] for name in RUNS}
    quiet = {name: [] for name in RUNS}
    for seed in range(STARTS):
        (state_dict, warm), c_qpos, c_contact = c_episode(env, seed, actions[seed])
        f32 = jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), state_dict)
        runs = {
            RUNS[0]: jax.device_get(
                run(
                    start,
                    f32,
                    jnp.asarray(warm, jnp.float32),
                    jnp.asarray(actions[seed], jnp.float32),
                )
            ),
            RUNS[1]: c_episode(
                env,
                seed,
                actions[seed],
                start=(kicked(state_dict, seed), warm),
            )[1:],
            RUNS[2]: c_episode(env, seed, actions[seed], tight=True)[1:],
        }
        for name, (qpos, contact) in runs.items():
            gaps[name].append(np.abs(qpos - c_qpos).max(axis=1))
            quiet[name].append(~(c_contact | contact))
    env.close()
    length = task.episode_length
    return {name: row(task_id, gaps[name], quiet[name], length) for name in RUNS}


if __name__ == "__main__":
    rows = [report(task_id) for task_id in DENSE_IDS]
    lines = [
        f"Largest qpos gap from C at the model's settings, median (max) over"
        f" {STARTS} starts under uniform random actions. Contact steps: the share"
        " of steps with a contact on either side. Growth: the median ratio of"
        " successive gaps over contact-free steps (count). Past 1e-3: the starts"
        " whose gap passes 1e-3, and the median first step it does.",
    ]
    header = "| Task | Contact steps | " + " | ".join(f"Step {m}" for m in MARKS)
    for name in RUNS:
        lines += ["", f"{name}:", "", header + " | Growth | Past 1e-3 |"]
        lines += [r[name] for r in rows]
    out = Path(__file__).parent / "results" / "drift-4.2-warp.txt"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
