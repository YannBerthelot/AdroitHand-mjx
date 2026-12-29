"""labd job files for the learning-curve comparison (tools/curves.py).

One job per task and seed on the Gymnasium-Robotics side, which steps in
Python on the CPU (gpu = "none", JAX_PLATFORMS=cpu, single-threaded XLA),
and one job per task and --seeds-per-job seeds on the adroithand-mjx side,
which trains them in one program on any GPU (Ajax's train(seed=[...])).
Every job runs the pinned clone --repo (made by tools/curves_venv.sh) at
--commit: it first checks with git -C that the clone is at that commit and
unchanged, and refuses to run otherwise. It runs in --runs (C MuJoCo writes
MUJOCO_LOG.TXT to the working directory), and resumes from its last chunk
when labd runs it again (checkpoint = true).

Each job's RAM, VRAM and hours come from the records of earlier runs
(tools/curves.py's OUT files, --pilot), never guessed: the largest peak
memory per seed times --margin, and the hours of --steps at the slowest
whole-run rate times --hours-margin. A whole run's rate counts its compiles
and its steps before learning_starts, which train nothing: small against a
million steps, it underrates a short smoke run by up to a third (30,000
steps, 10,000 of them before learning_starts), which --hours-margin covers.
A packed run's memory and time are taken per seed and scaled to the job's
seeds, which errs high. --after-ok holds the adroithand-mjx jobs until the
named jobs have succeeded. --lanes N keeps at most N Gymnasium-Robotics
jobs running: each job waits for the end of the one N before it
(after_any), as labd has no cap of its own (the owner's limit, 12-29: 20).
labd never reuses a job id, even a cancelled one: a new submission takes a
new --tag.

    python tools/curves_jobs.py --pilot smoke/*.jsonl --repo CLONE \\
        --commit 1b6e0cb... --runs RUNS --out jobs/ --tag a --seeds 5
"""

import argparse
import json
import math
from pathlib import Path

SIDES = ("gymnasium-robotics", "adroithand-mjx")
DENSE = (
    "AdroitHandDoor-v2",
    "AdroitHandHammer-v2",
    "AdroitHandPen-v2",
    "AdroitHandRelocate-v2",
)
ENV = {
    "gymnasium-robotics": {
        "JAX_PLATFORMS": "cpu",
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        # PJRT_NPROC sizes XLA's CPU thread pools (xla/pjrt/utils.cc).
        "PJRT_NPROC": "1",
        "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false",
    },
    "adroithand-mjx": {
        "JAX_PLATFORMS": "cuda,cpu",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        "LD_LIBRARY_PATH": "",
    },
}
# Both sides keep about one core busy (cpu_s over wall_s in the smoke runs:
# 1.05 for Gymnasium-Robotics, 0.94 for adroithand-mjx on a GPU).
CPUS = {"gymnasium-robotics": 1, "adroithand-mjx": 1}


def pilot_sizes(paths: list[Path]) -> dict:
    """Per side: the peak host and device memory of any run (GB per seed of
    its job), and the slowest whole-run rate (seconds per step per seed)."""
    sizes: dict = {}
    for path in paths:
        for row in map(json.loads, path.read_text().splitlines()):
            size = sizes.setdefault(
                row["side"], {"rss_gb": 0.0, "device_gb": 0.0, "rate": 0.0}
            )
            n = row["seeds_in_job"]
            size["rss_gb"] = max(size["rss_gb"], row["rss_gb"] / n)
            size["device_gb"] = max(size["device_gb"], row["device_peak_gb"] / n)
            # The last evaluation is at the run's last step (curves.py).
            size["rate"] = max(size["rate"], row["wall_s"] / (row["steps"][-1] * n))
    return sizes


def toml(value) -> str:
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{k} = {toml(v)}" for k, v in value.items()) + " }"
    return json.dumps(value)


def job_name(seeds: list[int]) -> str:
    return f"s{seeds[0]:02d}" + (f"-{seeds[-1]:02d}" if len(seeds) > 1 else "")


def job_id(side: str, task: str, seeds: list[int], args) -> str:
    return f"adroit-curves-{args.tag}-{side}-{task}-{job_name(seeds)}"


def job(
    side: str, task: str, seeds: list[int], size: dict, args, after: str = ""
) -> str:
    """One job training seeds together: a file of records for each seed, one
    log and one set of chunks and checkpoint for the job."""
    first, last, repo = seeds[0], seeds[-1], args.repo
    name = job_name(seeds)
    log = f"{args.runs}/{side}-{task}-{name}.log"
    run = (
        f"{repo}/.venv/bin/python {repo}/tools/curves.py --side {side}"
        f" --task {task} --seed {' '.join(map(str, seeds))} --steps {args.steps}"
        f" --out '{args.runs}/{side}-{task}-{{seed}}.jsonl'"
    )
    refuse = f'{{ echo "the clone is not {args.commit}, unchanged" >> {log}; exit 2; }}'
    guard = (
        f'[ "$(git -C {repo} rev-parse HEAD)" = {args.commit} ]'
        f' && [ -z "$(git -C {repo} status --porcelain)" ] || {refuse}'
    )
    command = f'{guard}; {run} >> {log} 2>&1; s=$?; echo "exit $s" >> {log}; exit $s'
    hours = size["rate"] * len(seeds) * args.steps / 3600
    fields = {
        "id": job_id(side, task, seeds, args),
        "project": "adroithand-mjx",
        "kind": "learning",
        **({"session": args.session} if args.session else {}),
        "cmd": ["bash", "-c", command],
        "cwd": args.runs,
        # On a shared GPU labd runs the job as another user, for whom git
        # refuses a clone it does not own ("dubious ownership"): the guard
        # and curves.py's own checks call git.
        "env": {
            **ENV[side],
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "safe.directory",
            "GIT_CONFIG_VALUE_0": repo,
        },
        "gpu": "none" if side == "gymnasium-robotics" else "any",
        "ram_gb": math.ceil(2 * size["rss_gb"] * len(seeds) * args.margin) / 2,
        "cpus": CPUS[side],
        "max_hours": math.ceil(hours * args.hours_margin),
        "retries": 8,
        "resume_exit": [3],
        "checkpoint": True,
    }
    if after:
        fields["after_any"] = [after]
    if side == "adroithand-mjx":
        # XLA's peak, plus the CUDA context and Warp's own buffers.
        device = size["device_gb"] * len(seeds)
        fields["vram_gb"] = math.ceil(2 * (device + 1) * args.margin) / 2
        if args.after_ok:
            fields["after_ok"] = args.after_ok
    return "[[jobs]]\n" + "".join(f"{k} = {toml(v)}\n" for k, v in fields.items())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pilot", type=Path, nargs="+", required=True)
    parser.add_argument("--repo", required=True, help="pinned clone, with .venv")
    parser.add_argument("--commit", required=True, help="the clone's full commit")
    parser.add_argument("--runs", required=True, help="where records and logs go")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", default=DENSE)
    parser.add_argument("--seeds", type=int, default=5, help="per task and side")
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument(
        "--seeds-per-job", type=int, default=5,
        help="adroithand-mjx seeds trained together in one GPU process",
    )  # fmt: skip
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--tag", required=True, help="new for every submission")
    parser.add_argument("--session", help="the session labd tells of failures")
    parser.add_argument("--margin", type=float, default=1.5, help="on memory")
    parser.add_argument("--hours-margin", type=float, default=2.0)
    parser.add_argument("--after-ok", nargs="+", help="labd job ids")
    parser.add_argument(
        "--lanes", type=int, default=20,
        help="Gymnasium-Robotics jobs at most at once: each waits for the one"
        " --lanes before it (after_any); 0 for no limit (owner 12-29: 20)",
    )  # fmt: skip
    args = parser.parse_args()
    if Path(args.runs).is_relative_to(args.repo):
        raise SystemExit("--runs inside the clone would leave it changed")
    sizes = pilot_sizes(args.pilot)
    seeds = list(range(args.first_seed, args.first_seed + args.seeds))
    args.out.mkdir(parents=True, exist_ok=True)
    for side in SIDES:
        k = args.seeds_per_job if side == "adroithand-mjx" else 1
        groups = [seeds[i : i + k] for i in range(0, len(seeds), k)]
        work = [(t, g) for t in args.tasks for g in groups]
        lanes = args.lanes if side == "gymnasium-robotics" else 0
        jobs = []
        for k, (task, group) in enumerate(work):
            before = work[k - lanes] if lanes and k >= lanes else None
            after = job_id(side, before[0], before[1], args) if before else ""
            jobs.append(job(side, task, group, sizes[side], args, after))
        hours = len(args.tasks) * len(seeds) * sizes[side]["rate"] * args.steps / 3600
        header = (
            f"# tools/curves_jobs.py: {side}, {len(jobs)} jobs of {k} seeds,"
            f" tasks {list(args.tasks)}, seeds {seeds}, {args.steps:,} steps,"
            f" adroithand-mjx {args.commit} in {args.repo}.\n"
            f"# Sizes: {json.dumps(sizes[side])} (rate: s per step per seed),"
            f" memory x {args.margin}, hours x {args.hours_margin}.\n"
            f"# Expected: {hours:,.1f} job-hours at the slowest whole-run rate.\n\n"
        )
        (args.out / f"{side}.jobs.toml").write_text(header + "\n".join(jobs))
        print(f"{args.out / f'{side}.jobs.toml'}: {len(jobs)} jobs, {hours:,.1f} h")


if __name__ == "__main__":
    main()
