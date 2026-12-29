"""Environment steps per second: Gymnasium-Robotics (C MuJoCo) against adroithand-mjx.

Both sides take uniform random actions in [-1, 1], the action space of both,
and start a new episode when one ends, as training does. No Adroit task
terminates and every episode is truncated at 200 steps, so all environments
of a batch end together, and --steps is a whole number of episodes.

adroithand-mjx runs, on the default JAX device, one jitted program: a scan
of a vmapped step over each episode, then a vmapped reset. Compilation and
one warm-up run are timed apart and left out of the rate. MuJoCo Warp gives
all the worlds one contact buffer, which make() sizes for 1,024 worlds
(base.WARP_WORLDS): a larger batch that fills the buffer raises instead of
dropping contacts.

Gymnasium-Robotics runs in Gymnasium's vector environments, with their
next-step auto-reset (a step after a truncation resets that copy): "sync"
steps every copy in one process (one core); "async" runs one process per copy.

Each rate is the median of --repeats runs of --steps steps; each row is one
JSON line, with every repeat's rate and where the rows ran.

    python tools/speed.py --side warp --task AdroitHandDoor-v2 --envs 1 16 256 1024
    JAX_PLATFORMS=cpu python tools/speed.py --side sync async --envs 1 6
"""

import argparse
import json
import statistics
import time

import numpy as np

from checkout import committed
from curves import EPISODE_STEPS, gymnasium_robotics_env, provenance

DENSE = (
    "AdroitHandDoor-v2",
    "AdroitHandHammer-v2",
    "AdroitHandPen-v2",
    "AdroitHandRelocate-v2",
)


def warp_rates(task_id: str, n_envs: int, steps: int, repeats: int) -> dict:
    import jax

    import adroithand_mjx

    task = adroithand_mjx.make(task_id)
    reset, step = jax.vmap(task.reset), jax.vmap(task.step)

    def episode(states, key):
        def one_step(states, key):
            shape = (n_envs, task.action_size)
            return step(states, jax.random.uniform(key, shape, minval=-1.0)), None

        keys = jax.random.split(key, EPISODE_STEPS + 1)
        states = jax.lax.scan(one_step, states, keys[1:])[0]
        return reset(jax.random.split(keys[0], n_envs)), None

    @jax.jit
    def run(states, key):
        return jax.lax.scan(
            episode, states, jax.random.split(key, steps // EPISODE_STEPS)
        )[0]

    states = reset(jax.random.split(jax.random.key(0), n_envs))
    began = time.perf_counter()
    compiled = run.lower(states, jax.random.key(1)).compile()
    compile_s = time.perf_counter() - began
    jax.block_until_ready(compiled(states, jax.random.key(1)))  # warm-up
    rates = []
    for repeat in range(repeats):
        began = time.perf_counter()
        jax.block_until_ready(compiled(states, jax.random.key(2 + repeat)))
        rates.append(n_envs * steps / (time.perf_counter() - began))
    return {"side": "adroithand-mjx", "compile_s": round(compile_s, 1), "rates": rates}


def gymnasium_rates(
    task_id: str, n_envs: int, steps: int, repeats: int, mode: str
) -> dict:
    import gymnasium

    gymnasium_robotics_env(task_id).close()  # registers Gymnasium-Robotics' ids
    envs = gymnasium.make_vec(task_id, num_envs=n_envs, vectorization_mode=mode)
    envs.reset(seed=0)
    draws = np.random.default_rng(0).uniform(
        -1.0, 1.0, (steps, *envs.action_space.shape)
    )
    rates = []
    for _ in range(repeats):
        began = time.perf_counter()
        for action in draws.astype(envs.action_space.dtype):
            envs.step(action)
        rates.append(n_envs * steps / (time.perf_counter() - began))
    envs.close()
    return {"side": f"gymnasium-robotics ({mode})", "compile_s": 0.0, "rates": rates}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--side", choices=("warp", "sync", "async"), nargs="+", required=True
    )
    parser.add_argument("--task", nargs="+", default=DENSE)
    parser.add_argument("--envs", type=int, nargs="+", default=[1, 16, 256, 1024])
    parser.add_argument("--steps", type=int, default=1000, help="whole episodes")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", default="speed.jsonl")
    args = parser.parse_args()
    if args.steps % EPISODE_STEPS:
        raise SystemExit(f"--steps must be whole episodes of {EPISODE_STEPS} steps")
    code = committed()
    with open(args.out, "a") as out:
        for task_id in args.task:
            for side in args.side:
                for n_envs in args.envs:
                    if side == "warp":
                        row = warp_rates(task_id, n_envs, args.steps, args.repeats)
                    else:
                        row = gymnasium_rates(
                            task_id, n_envs, args.steps, args.repeats, side
                        )
                    row.update(
                        task=task_id, n_envs=n_envs, steps=args.steps, tool_commit=code
                    )
                    row.update(
                        steps_per_second=statistics.median(row["rates"]), **provenance()
                    )
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                    print(
                        f"{task_id:22} {row['side']:27} {n_envs:5} envs"
                        f" {row['steps_per_second']:11,.0f} steps/s"
                        f" (compile {row['compile_s']} s)",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
