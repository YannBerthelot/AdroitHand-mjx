# Check 7: speed

Measured on 2026-12-30 on one machine (bob: AMD EPYC 9454, NVIDIA L40S), at
adroithand-mjx b9943f1. The package's `src/` at b9943f1 is the same as at
1b6e0cb, the learning curves' commit; the later commits change only the
tools. Both sides run Ajax 4fad023d, JAX 0.11.2 and MuJoCo 4.2.0; the Warp
side runs warp-lang 1.20.0, and the C side Gymnasium-Robotics 1.4.3 with
Gymnasium 1.3.0. The method follows metaworld-mjx's speed check
(metaworld-mjx's `docs/checks.md`, Speed). The records are in
`tools/audit/results/check7/`.

## What was measured

- **Environment steps per second** (`tools/speed.py`). Both sides take uniform
  random actions and start a new episode every 200 steps, as training does.
  Each rate is the median of 3 runs of 1,000 steps, with compilation and a
  warm-up run left out.
  - adroithand-mjx on MuJoCo Warp: 1, 16, 256 and 1,024 environments in one
    jitted program.
  - Gymnasium-Robotics on C MuJoCo: Gymnasium's vector environments, "sync"
    (one process) and "async" (one process per environment), with 1 and 6
    environments.
- **SAC's training cost** (`tools/train_cost.py`). Ajax's SAC with Ajax's
  defaults, the learning curves' agent, trains 15,000 steps as a warm-up, then
  two timed calls of 2,000 and 12,000 steps from the warm-up's state. A call
  costs a fixed time besides the call's steps, so the cost of a step is the
  difference of the two calls' times divided by the 10,000 steps that
  separate the two calls.
  The timings leave out evaluations: the learning curves evaluate 10 episodes
  every 10,000 steps, about 15 percent of a chunk's time in the pilot.
  - adroithand-mjx: 1, 10, 50 and 200 seeds in one process on Door and
    Relocate, and 1 and 200 seeds on Hammer and Pen.
  - Gymnasium-Robotics: 1 seed a process on each task, then 6 Door seeds side
    by side, one a core, on the 6 cores of one L3 cache.

## Where the timings ran

- **GPU part.** GPU 2 with no other job on the card, one timing job at a
  time, with 2 host threads booked for each job but not locked; the rest of
  bob was busy meanwhile (the owner lent GPU 2 for the night of 2026-12-30).
- **CPU part.** labd plan 2026-12-30-adroit-speed-cpu, approved by the owner:
  one locked L3 group of 6 cores with those cores' siblings idle, one timing job at a
  time. labd measured no outside use of the locked cores during any of the
  six jobs.

## Steps per second

| Task | Warp, 1 env | Warp, 16 | Warp, 256 | Warp, 1,024 | C sync, 1 | C sync, 6 | C async, 1 | C async, 6 |
|---|---|---|---|---|---|---|---|---|
| Door | 414 | 3,620 | 23,977 | 70,153 | 5,259 | 5,482 | 3,270 | 14,116 |
| Hammer | 337 | 2,956 | 26,191 | 86,409 | 3,770 | 4,012 | 2,618 | 11,618 |
| Pen | 340 | 1,996 | 16,369 | 56,897 | 5,540 | 5,624 | 3,353 | 14,294 |
| Relocate | 401 | 3,815 | 29,878 | 84,708 | 5,283 | 5,417 | 3,363 | 12,557 |

The three runs behind each Warp and C sync rate agree within 6 percent. C async
varies more, by up to 24 percent across the three runs with 6 processes (Relocate).

## SAC's training cost

Hours per 100,000 steps of every seed in the process together:

| Task | Warp, 1 seed | Warp, 10 | Warp, 50 | Warp, 200 | C, 1 seed alone | C, 6 at once (each) |
|---|---|---|---|---|---|---|
| Door | 0.098 | 0.310 | 0.734 | 1.387 | 0.246 | 0.293 |
| Hammer | 0.095 | | | 1.146 | 0.249 | |
| Pen | 0.088 | | | 0.947 | 0.239 | |
| Relocate | 0.077 | 0.127 | 0.260 | 0.742 | 0.249 | |

Each C process kept one core busy. Six Door seeds on one L3 cache cost each
seed 19 percent more than one seed alone.

**Out to 200 seeds, 1,000,000 steps each, evaluations left out:**

| Seeds | C core-hours, Door | Warp GPU hours, Door | Warp GPU hours, Relocate |
|---|---|---|---|
| 1 | 2.5 | 1.0 | 0.8 |
| 10 | 29 | 3.1 | 1.3 |
| 50 | 146 | 7.3 | 2.6 |
| 200 | 586 | 13.9 | 7.4 |

The C column is one seed a process at the 6-at-once rate, from 10 seeds up;
the Warp columns are the measured points, with all seeds in one process. At
200 seeds on Door, one hour of the L40S does the work of about 42
core-hours. The C side's cost when sharing a cache was measured on Door only;
at the one-seed-alone rates, 200 seeds take 478 to 498 core-hours on Hammer,
Pen and Relocate, against 7.4 GPU hours on Relocate, 11.5 on Hammer and 9.5 on Pen.

## Memory

- **Timed runs** (replay of 29,000 steps). Warp: 2.4 to 2.8 GB of host RAM at
  1 and 10 seeds, 3.4 to 3.5 GB at 50 and 4.6 to 4.7 GB at 200; 1.5 to 1.6 GB
  on the GPU at 200 seeds. C: 2.3 GB a process.
- **The learning curves' runs** (replay of 1,000,000 steps, checkpointed
  every chunk). The pilot's Warp jobs peaked near 1.8 GB a seed. Probes on GPU
  2 with Ajax 4fad023d (exploratory: 5 seeds, Door) split that peak into a
  base of about 2.5 GB, the replay at 0.26 GB a seed, and growth from the
  chunks: each reload of a checkpoint compiled the training programs again
  and left 0.35 to 0.5 GB behind, and the call after a reload peaked 1.2 to
  1.5 GB higher. Repeated training calls without a reload stayed flat. Ajax PR
  #702 (merged 2026-12-29) lets a loaded state reuse the compiled programs.
  Check 6 keeps Ajax 4fad023d, so check 6's 10-seed Warp jobs book 24.5 GB.

## Leads (exploratory)

- Every GPU run kept exactly one host core busy at every seed count, so the
  training loop on the GPU may be bound by one host thread.
- On the GPU, a Door step costs 1.9 to 2.8 times a Relocate step from 10 to
  200 seeds; on the CPU, the four tasks cost the same within 5 percent.
- At 50 and 200 seeds on Door, the two-call estimate of a call's fixed cost is
  slightly negative (-2.5 s and -7.1 s): a step cost a little more in the
  12,000-step call than in the 2,000-step one. The per-step figures above are
  the difference of the two calls, so the per-step figures include that rise.

## Open questions

- The GPU part's host cores were booked, not locked. A rerun on locked cores
  would show how much of the GPU side's time the busy host added.
- Evaluation cost is not in the hours above. The learning curves' records give
  the full time of each run for comparison.
