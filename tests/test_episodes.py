"""Whole episodes under one policy agree with Gymnasium-Robotics in distribution.

Contract (the handover's check 5, with the owner's choices of 2026-12-27):
under the same policy, uniform random actions in the action space [-1, 1],
an episode's return and its success (any step with success) are
statistically equivalent between the package and Gymnasium-Robotics on C
MuJoCo. Equivalence is TOST at alpha 0.05: the 90% confidence interval of
the difference lies inside the margin.

- Returns of dense tasks: margin 5% of C's mean return.
- Success rates, all tasks: margin 5 percentage points. Sparse returns are
  constant or centred near zero, so success carries their test.

Each side draws its own initial states and actions: the draws follow the
same distributions, not the same random stream. Episode counts give 80%
power when the sides do not differ (owner's rule, 2026-12-27), at least 100:
n = (2.93 sqrt(cv_a^2 + cv_b^2) / 0.05)^2 for returns, with C's cv (Door
0.012, Hammer 0.019, Pen 0.365 over 1,000 episodes, Relocate 1.06 over
1,500), and n = 2.93^2 (p_a q_a + p_b q_b) / 0.05^2 for success rates, with
C's p (Pen 0.083, Relocate 0.003). 2.93 is 1.645 (the 90% interval) plus
1.28 (80% power). Relocate's 8,000 episodes are meant for the GPU tier,
where Warp takes seconds; C takes about 3 minutes.
"""

import gymnasium
import jax
import numpy as np
import pytest

import adroithand_mjx as adroit
from conftest import DENSE_IDS, SPARSE_IDS

EPISODES = {
    "AdroitHandDoor-v2": 100,
    "AdroitHandHammer-v2": 100,
    "AdroitHandPen-v2": 1000,
    "AdroitHandRelocate-v2": 8000,
    "AdroitHandDoorSparse-v2": 100,
    "AdroitHandHammerSparse-v2": 100,
    "AdroitHandPenSparse-v2": 1000,
    "AdroitHandRelocateSparse-v2": 100,
}
CHUNK = 100  # episodes vmapped at once: one compiled shape, about 1 GB
# One-sided 95% quantile of Student's t at 99 degrees of freedom, the fewest
# Welch's test can give with 100 episodes a side (scipy is not a dependency).
T95 = 1.6604
RETURN_MARGIN, SUCCESS_MARGIN = 0.05, 0.05


def by_cost(task_ids):
    """A thousand episodes or more run past the medium tier on a CPU."""
    return [
        pytest.param(
            t, marks=pytest.mark.large if EPISODES[t] >= 1000 else pytest.mark.medium
        )
        for t in task_ids
    ]


def gymnasium_episodes(task_id, episodes):
    env = gymnasium.make(task_id)
    returns, success = np.zeros(episodes), np.zeros(episodes)
    for episode in range(episodes):
        actions = np.random.default_rng(episode)
        env.reset(seed=episode)
        done = False
        while not done:
            action = actions.uniform(-1.0, 1.0, env.action_space.shape)
            _, reward, terminated, truncated, info = env.step(action)
            returns[episode] += reward
            success[episode] = max(success[episode], info["success"])
            done = terminated or truncated
    env.close()
    return returns, success


def package_episodes(task_id, episodes):
    task = adroit.make(task_id)

    def episode(key):
        reset_key, action_key = jax.random.split(key)

        def step(state, key):
            action = jax.random.uniform(
                key, (task.action_size,), minval=-1.0, maxval=1.0
            )
            state = task.step(state, action)
            return state, (state.reward, state.metrics["success"])

        keys = jax.random.split(action_key, task.episode_length)
        _, (rewards, success) = jax.lax.scan(step, task.reset(reset_key), keys)
        return rewards.sum(), success.max()

    run = jax.jit(jax.vmap(episode))
    keys = jax.random.split(jax.random.key(7), episodes).reshape(-1, CHUNK)
    chunks = [jax.device_get(run(chunk)) for chunk in keys]
    return [
        np.concatenate(part).astype(np.float64) for part in zip(*chunks, strict=True)
    ]


def difference_interval(a, b):
    """The 90% Welch interval of mean(a) - mean(b)."""
    error = np.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size)
    gap = a.mean() - b.mean()
    return gap - T95 * error, gap + T95 * error


@pytest.mark.parametrize("task_id", by_cost(DENSE_IDS + SPARSE_IDS))
def test_episodes_under_random_actions_match_gymnasium_robotics(task_id):
    """Catches physics or reward departures too small for one step to show
    but large enough to move an episode's return or success, such as a
    contact rule that only matters once the hand presses on an object."""
    episodes = EPISODES[task_id]
    c_returns, c_success = gymnasium_episodes(task_id, episodes)
    returns, success = package_episodes(task_id, episodes)
    low, high = difference_interval(returns, c_returns)
    s_low, s_high = difference_interval(success, c_success)
    margin = RETURN_MARGIN * abs(c_returns.mean())
    print(
        f"{task_id}, {episodes} episodes a side: return {returns.mean():.4g}"
        f" against C's {c_returns.mean():.4g}, 90% interval [{low:.3g}, {high:.3g}]"
        f" (margin {margin:.3g}); success {success.mean():.3f} against"
        f" {c_success.mean():.3f}, interval [{s_low:.3f}, {s_high:.3f}]"
    )
    assert -SUCCESS_MARGIN < s_low and s_high < SUCCESS_MARGIN
    if task_id in DENSE_IDS:
        assert -margin < low and high < margin
