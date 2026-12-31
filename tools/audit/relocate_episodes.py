"""Check 5's confirmatory test for Relocate dense (results/relocate-check5-confirm.md).

8,000 fresh episodes a side under uniform random actions. TOST on the
episode return, plus exploratory parts: the distance term, the steps with
the object lifted, and success.

usage: uv run python tools/audit/relocate_episodes.py [episodes]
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

gymnasium.register_envs(gymnasium_robotics)
TASK = "AdroitHandRelocate-v2"
EPISODES = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
FIRST_SEED, KEY, CHUNK = 200_000, 9, 100
T95 = 1.645  # one-sided 95% normal quantile; Welch's df here is in the thousands
PARTS = ("return", "distance term", "lifted steps", "success")


def c_side():
    env = gymnasium.make(TASK)
    reference = env.unwrapped
    parts = np.zeros((EPISODES, 4))
    for episode in range(EPISODES):
        seed = FIRST_SEED + episode
        actions = np.random.default_rng(seed)
        env.reset(seed=seed)
        done = False
        while not done:
            action = actions.uniform(-1.0, 1.0, env.action_space.shape)
            _, reward, terminated, truncated, info = env.step(action)
            data = reference.data
            palm = data.site_xpos[reference.S_grasp_site_id]
            obj = data.xpos[reference.obj_body_id]
            parts[episode] += (
                reward,
                -0.1 * np.linalg.norm(palm - obj),
                obj[2] > 0.04,
                0,
            )
            parts[episode, 3] = max(parts[episode, 3], info["success"])
            done = terminated or truncated
        if episode % 500 == 499:
            print(f"C: {episode + 1} episodes", flush=True)
    env.close()
    return parts


def package_side():
    task = adroit.make(TASK)

    def episode(key):
        reset_key, action_key = jax.random.split(key)

        def step(state, key):
            action = jax.random.uniform(
                key, (task.action_size,), minval=-1.0, maxval=1.0
            )
            state = task.step(state, action)
            palm = state.data.site_xpos[task.S_grasp_site_id]
            obj = state.data.xpos[task.obj_body_id]
            row = (state.reward, -0.1 * jnp.linalg.norm(palm - obj), obj[2] > 0.04)
            return state, (*row, state.metrics["success"])

        keys = jax.random.split(action_key, task.episode_length)
        _, (reward, distance, lifted, success) = jax.lax.scan(
            step, task.reset(reset_key), keys
        )
        return jnp.stack([reward.sum(), distance.sum(), lifted.sum(), success.max()])

    run = jax.jit(jax.vmap(episode))
    keys = jax.random.split(jax.random.key(KEY), EPISODES).reshape(-1, CHUNK)
    chunks = []
    for i, chunk in enumerate(keys):
        chunks.append(np.asarray(jax.device_get(run(chunk)), np.float64))
        if i % 5 == 4:
            print(f"Warp: {(i + 1) * CHUNK} episodes", flush=True)
    return np.concatenate(chunks)


if __name__ == "__main__":
    c, warp = c_side(), package_side()
    out = Path(__file__).parent / "results" / "relocate-episodes-4.2-warp.txt"
    lines = [
        f"{TASK}, {EPISODES} episodes a side, C seeds from {FIRST_SEED}, key {KEY}",
        "",
    ]
    lines.append(
        "| Part | Warp mean | C mean | Warp sd | C sd | Warp - C, 90% interval |"
    )
    for i, name in enumerate(PARTS):
        error = np.sqrt(
            warp[:, i].var(ddof=1) / EPISODES + c[:, i].var(ddof=1) / EPISODES
        )
        gap = warp[:, i].mean() - c[:, i].mean()
        lines.append(
            f"| {name} | {warp[:, i].mean():.4g} | {c[:, i].mean():.4g} |"
            f" {warp[:, i].std(ddof=1):.3g} | {c[:, i].std(ddof=1):.3g} |"
            f" [{gap - T95 * error:.3g}, {gap + T95 * error:.3g}] |"
        )
    lines.append(f"\nMargin on the return: +-{0.05 * abs(c[:, 0].mean()):.3g}")
    out.write_text("\n".join(lines) + "\n")
    np.savez(out.with_suffix(".npz"), c=c, warp=warp)
    print("\n".join(lines))
