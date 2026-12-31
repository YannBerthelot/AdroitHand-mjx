"""Learning curves of one Ajax agent on Gymnasium-Robotics' Adroit Hand and on adroithand-mjx.

The same agent (Ajax's, default settings) trains on one task, on one side:

* "gymnasium-robotics": Gymnasium-Robotics' own environment,
  ``gymnasium.make(TASK)``, on C MuJoCo, stepped in Python (Ajax's
  GymnasiumEnv), the agent on the CPU; under ModelFields, a layer that
  changes no step but lets Ajax's checkpoint save the model fields a reset
  writes;
* "adroithand-mjx": adroithand_mjx.playground.PlaygroundTask on MuJoCo Warp,
  compiled with the agent.

Each side draws its own resets and actions: the draws follow the same
distributions, not the same stream, so seeds are not paired across sides.
Several adroithand-mjx seeds can share one process and one GPU program
(--seed 0 1 2 3 4 --out "runs/{seed}.jsonl", Ajax's train(seed=[...])).
Records stay one file and one row per seed, as when a seed runs alone; the
chunks and the checkpoint are the job's (OUT with the seed range).
Gymnasium-Robotics' side steps in Python: one seed a process there.

Episodes last the registry's 200 steps; no Adroit task terminates. Every
--eval-every steps the deterministic policy plays --eval-episodes fresh
episodes. A record keeps their mean return, their success rate (an episode
succeeding when Gymnasium-Robotics' success flag is set at one of its
steps) and their mean count of steps with success (the DAPG code the tasks
come from, mj_envs' evaluate_success, counts an episode a success past 25
such steps, 20 on Pen). No evaluation stops training at SAC's
learning_starts.

The runs use their own venv (tools/curves_venv.sh): jax 0.11.2 and
gymnasium 1.3.0, where the package's lock has 0.12.2 and 1.4.0, the physics
packages at the lock's versions. Every record holds the versions it ran on.

The run trains in chunks of --chunk steps (Ajax's split-run contract: a run
checkpointed, restored and resumed is the run never interrupted). After each
chunk the state goes to OUT.ckpt/ and the chunk's record to OUT.chunks.jsonl.
The same command run again after an interruption goes on from the last chunk
saved; a last line cut short (a kill during its write) is dropped, and its
chunk runs again. Once --steps are reached it appends the run's record to
OUT and removes the checkpoints; a run OUT already holds is not run again.
--max-chunks N stops after N chunks with exit code 3, "run the same command
again" (labd's resume_exit). Each chunk's record also holds its CPU time,
the cores it used on average, its threads and the CPUs it was allowed.

    python tools/curves.py --side gymnasium-robotics --task AdroitHandDoor-v2 \\
        --seed 0 --steps 1000000 --out curves/gymnasium-robotics-AdroitHandDoor-v2-0.jsonl
"""

import argparse
import json
import os
import pathlib
import resource
import socket
import subprocess
import sys
import time
from functools import partial

import gymnasium
import numpy as np

from checkout import committed

SIDES = ("gymnasium-robotics", "adroithand-mjx")
EPISODE_STEPS = 200  # Gymnasium-Robotics' registry: max_episode_steps


def gymnasium_robotics_env(task: str, **kwargs) -> gymnasium.Env:
    import gymnasium_robotics

    gymnasium.register_envs(gymnasium_robotics)
    return gymnasium.make(task, **kwargs)


class ModelFields(gymnasium.Wrapper):
    """An Adroit environment, holding the model fields its resets write as
    arrays of its own: ``body_pos`` (Door's door, Hammer's board, Relocate's
    ball), ``body_quat`` (Pen's target) and ``site_pos`` (Relocate's target).
    They are views of the MjModel. Ajax's Gymnasium checkpoint saves the
    arrays of every layer of a copy and writes them back in place, but no
    model field: without this layer a copy rebuilt in a new process keeps
    the model of the reset that built it, not that of the episode it
    resumes. Steps and resets are Gymnasium-Robotics' own."""

    def __init__(self, env: gymnasium.Env):
        super().__init__(env)
        model = env.unwrapped.model
        self.body_pos, self.body_quat = model.body_pos, model.body_quat
        self.site_pos = model.site_pos


def _with_model_fields(task: str, **kwargs) -> gymnasium.Env:
    return ModelFields(gymnasium_robotics_env(task, **kwargs))


# What the "gymnasium-robotics" side trains on: the task under ModelFields.
TRAINING_ID = "adroithand-mjx-curves/Adroit"
if TRAINING_ID not in gymnasium.registry:
    gymnasium.register(TRAINING_ID, entry_point=_with_model_fields)


def training_env(side: str, task: str):
    if side == "gymnasium-robotics":
        from ajax.environments.gymnasium import GymnasiumEnv

        return GymnasiumEnv(TRAINING_ID, task=task, max_episode_steps=EPISODE_STEPS)
    import adroithand_mjx
    from adroithand_mjx.playground import PlaygroundTask

    return PlaygroundTask(adroithand_mjx.make(task))


def seed_policy(agent, state, index):
    """The policy of seed number ``index`` of a train call: Ajax's
    agent.policy, on the state without the environment's, which a policy does
    not read. There MuJoCo Warp keeps its contact buffers once for every
    environment and seed, without the seeds' axis, and agent.policy indexes
    every leaf on it."""
    collector = state.collector_state.replace(_env_state=None)
    return agent.policy(state.replace(collector_state=collector), index)


def episode_seed(seed: int, step: int, episode: int) -> int:
    """The reset draw of an evaluation's episode: fixed by (seed, step,
    episode), so that a resumed run, whose evaluation is built anew,
    evaluates on the episodes of the run never cut."""
    return int(np.random.SeedSequence([seed, step, episode]).generate_state(1)[0])


class GymnasiumEvaluation:
    """Episodes of Gymnasium-Robotics' environment, one after another."""

    def __init__(self, task: str, seed: int, episodes: int):
        self.env, self.seed = gymnasium_robotics_env(task), seed
        self.episodes = episodes

    def __call__(self, agent, state, step: int) -> tuple[np.ndarray, np.ndarray]:
        """(returns, steps with success) of the one seed, shaped (1, episodes)."""
        policy = seed_policy(agent, state, 0)
        returns, successes = np.zeros(self.episodes), np.zeros(self.episodes)
        for episode in range(self.episodes):
            obs, _ = self.env.reset(seed=episode_seed(self.seed, step, episode))
            carry = policy.reset(1)
            for _ in range(EPISODE_STEPS):
                action, carry = policy.act(np.asarray(obs, np.float32)[None], carry)
                obs, reward, terminated, truncated, info = self.env.step(
                    np.asarray(action[0])
                )
                returns[episode] += reward
                successes[episode] += bool(info["success"])
                if terminated or truncated:
                    break
        return returns[None], successes[None]


def mjx_evaluation(env, seeds: list[int], episodes: int):
    """Episodes of env's task side by side, in one program for all seeds."""
    import jax
    import jax.numpy as jnp

    task = env.task

    # index is static: agent.policy checks it against the seed count in Python.
    @partial(jax.jit, static_argnames=("agent", "index"))
    def run(agent, state, key, index):
        reset, step = jax.vmap(task.reset), jax.vmap(task.step)
        policy = seed_policy(agent, state, index)

        def body(carry, _):
            env_state, acting, returns, successes = carry
            action, acting = policy.act(env_state.obs, acting)
            env_state = step(env_state, action)
            returns = returns + env_state.reward
            return (
                env_state,
                acting,
                returns,
                successes + env_state.metrics["success"],
            ), None

        start = (
            reset(jax.random.split(key, episodes)),
            policy.reset(episodes),
            jnp.zeros(episodes),
            jnp.zeros(episodes),
        )
        (_, _, returns, successes), _ = jax.lax.scan(
            body, start, None, length=EPISODE_STEPS
        )
        return returns, successes

    def evaluate(agent, state, at: int) -> tuple[np.ndarray, np.ndarray]:
        """(returns, steps with success) shaped (seeds, episodes); a seed's
        draws do not depend on the seeds it is packed with."""
        keys = [jax.random.fold_in(jax.random.PRNGKey(s), at) for s in seeds]
        played = [run(agent, state, k, index=i) for i, k in enumerate(keys)]
        return tuple(np.stack([np.asarray(p[j]) for p in played]) for j in (0, 1))

    return evaluate


def commit(module, name: str) -> str:
    """The commit distribution ``name`` (module) was loaded from: the one the
    installer recorded for an install from git (direct_url.json: Ajax in the
    learning venv); for an editable install or a source tree, its git
    checkout's, "-dirty" if any file there changed or was added since; else
    its version."""
    from importlib.metadata import PackageNotFoundError, distribution

    try:
        found = distribution(name)
        url = json.loads(found.read_text("direct_url.json") or "{}")
    except PackageNotFoundError:
        found, url = None, {"dir_info": {"editable": True}}
    if "vcs_info" in url:
        return url["vcs_info"]["commit_id"]
    if found is not None and not url.get("dir_info", {}).get("editable"):
        return found.version
    folder = pathlib.Path(module.__file__).resolve().parent

    def git(*arguments: str) -> subprocess.CompletedProcess:
        command = ["git", "-C", str(folder), *arguments]
        return subprocess.run(command, check=False, capture_output=True, text=True)

    head = git("rev-parse", "HEAD")
    if head.returncode:
        return "unknown"
    dirty = git("status", "--porcelain").stdout.strip()
    return head.stdout.strip() + ("-dirty" if dirty else "")


def provenance() -> dict:
    """Where a chunk ran: host, device, commits and versions."""
    from importlib.metadata import version

    import ajax
    import jax

    import adroithand_mjx

    device = jax.devices()[0]
    cpuinfo = pathlib.Path("/proc/cpuinfo")
    lines = cpuinfo.read_text().splitlines() if cpuinfo.exists() else []
    names = [line.split(":", 1)[1].strip() for line in lines if "model name" in line]
    packages = ("jax", "mujoco", "gymnasium", "gymnasium-robotics", "warp-lang")
    return {
        "host": socket.gethostname(),
        "device": f"{device.platform}:{device.device_kind}",
        "cpu": names[0] if names else "",
        "adroithand_mjx": commit(adroithand_mjx, "adroithand-mjx"),
        "ajax": commit(ajax, "ajax-rl"),
        "versions": {p: version(p) for p in packages},
    }


def peak_memory() -> dict:
    import jax

    scale = 2**30 if sys.platform == "darwin" else 2**20  # bytes / KiB
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale
    stats = jax.devices()[0].memory_stats() or {}
    device = stats.get("peak_bytes_in_use", 0) / 2**30
    return {"rss_gb": round(rss, 3), "device_peak_gb": round(device, 3)}


def cpu_seconds() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


def cpu_use(cpu_s: float, wall_s: float) -> dict:
    """A chunk's CPU time, the cores it kept busy on average, and the
    process's threads and allowed CPUs at its end (Linux; labd allows a
    job its cpus through systemd's AllowedCPUs)."""
    status = pathlib.Path("/proc/self/status")
    lines = status.read_text().splitlines() if status.exists() else []
    threads = [int(line.split()[1]) for line in lines if line.startswith("Threads:")]
    allowed = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 0
    return {
        "cpu_s": round(cpu_s, 1),
        "cores_used": round(cpu_s / wall_s, 2),
        "threads": threads[0] if threads else 0,
        "allowed_cpus": allowed,
    }


def read_records(path: pathlib.Path, repair: bool = False) -> list[dict]:
    """The rows of a JSON-lines file, less a last line cut short (a kill
    during its write leaves it without its newline); repair removes it from
    the file."""
    if not path.exists():
        return []
    complete, _, cut = path.read_text().rpartition("\n")
    if cut and repair:
        path.write_text(complete + "\n" if complete else "")
        print(f"{path}: dropped a last line cut short", flush=True)
    return [json.loads(line) for line in complete.splitlines() if line.strip()]


def report(step: int, total: int) -> None:
    """Replace $LAB_PROGRESS whole with the steps done, for labd's Gantt page."""
    if target := os.environ.get("LAB_PROGRESS"):
        pathlib.Path(target + ".tmp").write_text(
            json.dumps({"done": step, "total": total})
        )
        os.replace(target + ".tmp", target)


def job_files(args: argparse.Namespace) -> tuple[dict, str, dict]:
    """Per seed, its records file and whether it already holds this run; and
    the stem of the job's own files (chunks, checkpoint), one for all its
    seeds."""
    seeds = args.seed
    if args.side == "gymnasium-robotics" and len(seeds) != 1:
        sys.exit("Gymnasium-Robotics' side steps in Python: one seed a process")
    if len(seeds) != len(set(seeds)):
        sys.exit(f"--seed repeats a seed: {seeds}")
    if len(seeds) > 1 and "{seed}" not in args.out:
        sys.exit('several seeds need --out with "{seed}": a file for each')
    outs = {s: pathlib.Path(args.out.format(seed=s)) for s in seeds}
    stem = args.out.format(
        seed=f"{min(seeds)}-{max(seeds)}" if len(seeds) > 1 else seeds[0]
    )
    key = (args.side, args.task)
    is_done = {
        s: any(
            (r["side"], r["task"], r["seed"]) == (*key, s)
            for r in read_records(o, repair=True)
        )
        for s, o in outs.items()
    }
    return outs, stem, is_done


def run_chunk(agent, evaluate, state, args, start: int, end: int, points) -> tuple:
    """Train from start to end, evaluating at the points between: the state
    at end and the chunk's record (steps[k], returns[k], success[k],
    success_steps[k]: evaluation k, one value a seed)."""
    from ajax.agents.base import shared_counters

    seeds, options = args.seed, {"total_timesteps": args.steps, "logging_config": None}
    record = {"side": args.side, "task": args.task, "seeds": seeds}
    record.update(start=start, end=end, steps=[], returns=[], success=[])
    record.update(success_steps=[], eval_s=0.0)
    at = start
    for stop in [p for p in points if start < p < end] + [end]:
        state, _ = agent.train(
            seed=seeds, n_timesteps=stop - at, initial_state=state, **options
        )
        counters = shared_counters(state, agent.per_seed_update_counts)
        if (reached := int(counters["timestep"])) != stop:
            sys.exit(f"the call ended at step {reached}, not {stop}")
        at = stop
        if stop in points:
            timer = time.time()
            returns, successes = evaluate(agent, state, stop)
            record["eval_s"] += time.time() - timer
            record["steps"].append(stop)
            record["returns"].append(returns.mean(axis=1).tolist())
            record["success"].append((successes > 0).mean(axis=1).tolist())
            record["success_steps"].append(successes.mean(axis=1).tolist())
    return state, record


def run_row(args, agent, index: int, records: list[dict]) -> dict:
    """The run's record of seed number index, from its job's chunks. A packed
    job's time and memory are its own, shared by its seeds."""
    row = {
        "agent": args.agent,
        "task": args.task,
        "side": args.side,
        "seed": args.seed[index],
        "seeds_in_job": len(args.seed),
        "n_envs": agent.n_envs,
        "eval_episodes": args.eval_episodes,
        "steps": [x for r in records for x in r["steps"]],
        **{
            field: [x[index] for r in records for x in r[field]]
            for field in ("returns", "success", "success_steps")
        },
        **{
            field: sum(r[field] for r in records)
            for field in ("wall_s", "eval_s", "cpu_s")
        },
        "chunks": len(records),
        **{
            field: max(r[field] for r in records)
            for field in ("rss_gb", "device_peak_gb")
        },
    }
    # One value each when every chunk ran alike, else every one.
    for field in ("host", "device", "cpu", "adroithand_mjx", "ajax", "versions"):
        values = list(
            {json.dumps(r[field], sort_keys=True): r[field] for r in records}.values()
        )
        row[field] = values[0] if len(values) == 1 else values
    return row


def build_agent(args: argparse.Namespace) -> tuple:
    """The agent, its evaluation, and the steps it evaluates at."""
    import ajax

    seeds, env = args.seed, training_env(args.side, args.task)
    if args.side == "gymnasium-robotics":
        agent = getattr(ajax, args.agent)(env, env_params=env.default_params)
        evaluate = GymnasiumEvaluation(args.task, seeds[0], args.eval_episodes)
    else:
        # The replay's rows in pinned host memory, the device holding only each
        # update's batch (Ajax #619; owner, 12-18: GPU runs pack by host RAM).
        agent = getattr(ajax, args.agent)(env, replay_on_host=True)
        evaluate = mjx_evaluation(env, seeds, args.eval_episodes)
    starts = getattr(agent, "learning_starts", None)
    if starts and starts % args.chunk == 0 and starts < args.steps:
        sys.exit(f"a chunk would end at learning_starts ({starts}): pick another")
    points = range(args.eval_every, args.steps + 1, args.eval_every)
    return agent, evaluate, [p for p in points if p != starts]


class Chunks:
    """A job's chunk records (STEM.chunks.jsonl) and its one checkpoint
    (STEM.ckpt/step-END.pkl, END the last record's)."""

    def __init__(self, stem: str):
        self.folder = pathlib.Path(stem + ".ckpt")
        self.log = pathlib.Path(stem + ".chunks.jsonl")
        self.folder.mkdir(parents=True, exist_ok=True)
        self.records = read_records(self.log, repair=True)
        self.start = self.records[-1]["end"] if self.records else 0
        if self.start and not self.checkpoint(self.start).exists():
            print(f"no checkpoint at {self.start}: starting again from 0", flush=True)
            self.records, self.start = [], 0
            self.log.unlink()

    def checkpoint(self, step: int) -> pathlib.Path:
        return self.folder / f"step-{step}.pkl"

    def save(self, state, record: dict) -> None:
        from ajax.checkpoint import save_checkpoint

        end = record["end"]
        temporary = pathlib.Path(str(self.checkpoint(end)) + ".tmp")
        save_checkpoint(state, str(temporary))
        temporary.replace(self.checkpoint(end))
        with self.log.open("a") as file:
            file.write(json.dumps(record) + "\n")
        self.records.append(record)
        self.start = end
        # Only once the record names the new checkpoint: a run stopped in
        # between resumes from the one its last record names.
        self.remove(keep=self.checkpoint(end))

    def remove(self, keep: pathlib.Path | None = None) -> None:
        for path in self.folder.glob("step-*.pkl*"):
            if path != keep:
                path.unlink()


def train(args: argparse.Namespace) -> int:
    from ajax.checkpoint import load_checkpoint

    if args.steps % args.eval_every or args.chunk % args.eval_every:
        sys.exit("--steps and --chunk must be whole --eval-every intervals")
    committed()  # this checkout is its commit, refused at the start: no training lost
    outs, stem, is_done = job_files(args)
    if all(is_done.values()):
        print(f"{list(outs.values())} already hold this run", flush=True)
        return 0
    agent, evaluate, points = build_agent(args)
    chunks = Chunks(stem)
    print(f"{args.side} {args.task} {args.seed}: from {chunks.start}", flush=True)
    report(chunks.start, args.steps)
    for _ in range(args.max_chunks or sys.maxsize):
        if (start := chunks.start) >= args.steps:
            break
        end = min(start + args.chunk, args.steps)
        began, cpu = time.time(), cpu_seconds()
        path = str(chunks.checkpoint(start))
        state = (
            load_checkpoint(agent, path, total_timesteps=args.steps) if start else None
        )
        state, record = run_chunk(agent, evaluate, state, args, start, end, points)
        wall = time.time() - began
        record.update(wall_s=wall, **cpu_use(cpu_seconds() - cpu, wall))
        record.update(**peak_memory(), **provenance())
        chunks.save(state, record)
        del state
        print(
            f"chunk {start}-{end}: {wall:.0f} s ({record['eval_s']:.0f} s"
            f" evaluating), return {np.round(record['returns'][-1], 1).tolist()},"
            f" success {np.round(record['success'][-1], 2).tolist()}",
            flush=True,
        )
        report(end, args.steps)
    if chunks.start < args.steps:
        return 3  # --max-chunks reached: run the same command again
    for index, seed in enumerate(args.seed):
        if not is_done[seed]:
            row = run_row(args, agent, index, chunks.records)
            with open(outs[seed], "a") as file:
                file.write(json.dumps(row) + "\n")
    chunks.remove()
    chunks.folder.rmdir()
    chunks.log.unlink()
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--side", choices=SIDES, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, nargs="+", required=True)
    parser.add_argument("--agent", default="SAC")
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--eval-every", type=int, default=10_000)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--chunk", type=int, default=100_000)
    parser.add_argument("--max-chunks", type=int, default=0)
    parser.add_argument("--out", required=True)
    sys.exit(train(parser.parse_args()))


if __name__ == "__main__":
    main()
