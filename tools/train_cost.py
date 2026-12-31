"""What training costs, in hours and cores: Ajax's SAC on Gymnasium-Robotics' Adroit and on adroithand-mjx.

Trains the learning curves' agent (tools/curves.py: Ajax's SAC at its
defaults, one environment a seed) on one task and one side, with no
evaluation (logging_config=None), so a call's time is training's alone. The
first call runs --warmup steps: compilation, SAC's learning_starts random
steps and the first updates. Two timed calls follow from the first's state,
as a resumed run goes on, of the two --timed lengths. A call costs a fixed
time besides its steps (its own setup against the compiled program, tens of
seconds on MuJoCo Warp in the smokes), so the difference of the two calls
gives the time a step costs, and the rest of the shorter call the time a
call costs.

One JSON line a run: each call's steps and wall seconds; step_s and call_s;
the hours the process takes to train every one of its seeds 100,000 steps,
from step_s alone (a chunked run adds call_s for each of its calls); and
cores_used over the two timed calls' difference, the CPU seconds of the
process (all its threads) over its wall seconds. Hours x cores_used, plus
GPU hours, compare the sides like for like. Several adroithand-mjx seeds
share one process and one GPU program (--seed 0 1 ... 49); Gymnasium-Robotics
steps in Python, one seed a process, the agent on the CPU (JAX_PLATFORMS=cpu).

The replay holds --horizon steps (default: the run's), and memory grows with the
replay: the line records the process's peak host and device memory, so a
run sized for the timed steps says what packing seeds costs in time, and
the learning curves' records say what a 1,000,000-step replay costs in RAM.

    JAX_PLATFORMS=cpu python tools/train_cost.py --side gymnasium-robotics \\
        --task AdroitHandDoor-v2 --seed 0
    python tools/train_cost.py --side adroithand-mjx --task AdroitHandDoor-v2 \\
        --seed $(seq 0 49) --out cost.jsonl
"""

import argparse
import json
import time

from checkout import committed
from curves import SIDES, cpu_seconds, cpu_use, peak_memory, provenance, training_env


def timed_train(agent, seeds: list[int], steps: int, state, horizon: int) -> tuple:
    """The state after steps more steps, and the call's wall and CPU seconds."""
    from ajax.agents.base import shared_counters

    began, cpu = time.time(), cpu_seconds()
    state, _ = agent.train(
        seed=seeds,
        n_timesteps=steps,
        initial_state=state,
        total_timesteps=horizon,
        logging_config=None,
    )
    reached = int(shared_counters(state, agent.per_seed_update_counts)["timestep"])
    wall = time.time() - began
    return state, reached, wall, cpu_seconds() - cpu


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--side", choices=SIDES, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, nargs="+", required=True)
    parser.add_argument("--warmup", type=int, default=15_000)
    parser.add_argument("--timed", type=int, nargs=2, default=[2_000, 12_000])
    parser.add_argument("--horizon", type=int, help="replay size (default: the run's)")
    parser.add_argument("--out", default="train-cost.jsonl")
    args = parser.parse_args()
    short, long = sorted(args.timed)
    if args.side == "gymnasium-robotics" and len(args.seed) > 1:
        raise SystemExit("Gymnasium-Robotics trains one seed a process")
    if short == long:
        raise SystemExit("--timed takes two different lengths")
    code = committed()
    import ajax

    env = training_env(args.side, args.task)
    if args.side == "gymnasium-robotics":
        agent = ajax.SAC(env, env_params=env.default_params)
    else:
        agent = ajax.SAC(env, replay_on_host=True)  # as the learning curves run
    if args.warmup <= agent.learning_starts:
        raise SystemExit(
            f"--warmup must pass learning_starts ({agent.learning_starts})"
        )
    horizon = args.horizon or args.warmup + short + long
    state, _, warm_s, _ = timed_train(agent, args.seed, args.warmup, None, horizon)
    state, _, short_s, short_cpu = timed_train(agent, args.seed, short, state, horizon)
    state, reached, long_s, long_cpu = timed_train(
        agent, args.seed, long, state, horizon
    )
    if reached != args.warmup + short + long:
        raise SystemExit(f"the timed calls ended at step {reached}")
    step_s = (long_s - short_s) / (long - short)
    row = {
        "side": args.side,
        "task": args.task,
        "seeds": len(args.seed),
        "warmup": args.warmup,
        "timed": [short, long],
        "horizon": horizon,
        "warmup_s": round(warm_s, 1),
        "timed_s": [round(short_s, 1), round(long_s, 1)],
        "step_s": step_s,
        "call_s": round(short_s - short * step_s, 1),
        "hours_per_100k": step_s * 100_000 / 3600,
        **cpu_use(long_cpu - short_cpu, long_s - short_s),
        **peak_memory(),
        "tool_commit": code,
        **provenance(),
    }
    with open(args.out, "a") as out:
        out.write(json.dumps(row) + "\n")
    print(
        f"{args.side} {args.task} {len(args.seed)} seeds: {row['hours_per_100k']:.3f} h"
        f" per 100k steps on {row['cores_used']} cores, {row['call_s']} s a call"
        f" (warm-up {warm_s:.0f} s,"
        f" peak RAM {row['rss_gb']} GB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
