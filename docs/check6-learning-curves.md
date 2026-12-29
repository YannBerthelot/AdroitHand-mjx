# Check 6: learning curves, a test fixed before any data

Written on 2026-12-29, before any run of stage 1 started. The commit that adds
this file dates the test. The metric, the margin, the seed rule and the
handling of Relocate are the owner's choices of 2026-12-29, made from the pilot
below.

## What is compared

- **Agent.** SAC from Ajax at commit 4fad023d, with Ajax's defaults, trained
  for 1,000,000 steps and evaluated every 10,000 steps over 10 episodes.
- **Reference side.** Gymnasium-Robotics 1.4.3 with Gymnasium 1.3.0, on C
  MuJoCo 4.2.0.
- **Tested side.** adroithand-mjx at commit 1b6e0cb, on MuJoCo Warp
  (warp-lang 1.20.0) on an NVIDIA L40S.
- **Shared setup.** Both sides use JAX 0.11.2, and both run
  `tools/curves.py` from one pinned clone at commit 1b6e0cb.
- **Tasks with a test.** AdroitHandDoor-v2, AdroitHandHammer-v2 and
  AdroitHandPen-v2.
- **Relocate.** AdroitHandRelocate-v2 gets learning curves without a test:
  in the pilot, SAC succeeded on no seed of either side within 1,000,000
  steps. Whether a longer budget or an agent trained from demonstrations
  makes Relocate learnable remains an open question.
- **Seeds.** Fresh seeds, from 100 upward. The pilot's seeds 0 to 4 chose the
  metric and the margin, so the test leaves seeds 0 to 4 out.

## Metric

For each seed, the metric is the success rate averaged over the run's last 10
evaluations: the evaluations at 910,000 to 1,000,000 steps, 100 episodes in
all.

## Test

For each task, compute Welch's 90% confidence interval of the Warp seeds' mean
minus the C seeds' mean. The two sides are equivalent on the task when the
whole interval lies inside (-0.1, +0.1). The test is two one-sided tests
(TOST), each at α = 0.05, and each task is decided separately.

## Seed count: an internal pilot

1. **Stage 1** runs seeds 100 to 149: 50 seeds a side for each tested task.
2. **Re-estimation.** After stage 1, the seed count for each task is
   n = ⌈(2.93 · √(s_C² + s_W²) / 0.1)²⌉. Here s_C and s_W are the sample
   standard deviations of the metric over the stage-1 seeds of each side. The
   re-estimation never uses the difference of the means. The constant 2.93 is
   z(0.95) + z(0.90), the sum for 80% power at a true difference of zero.
3. **Stage 2** runs seeds 150 upward until each side has max(50, n) seeds.
   If n exceeds 500 for any task, stage 2 waits for the owner.
4. **The test** uses every seed of stage 1 and stage 2.

The design is the internal pilot of Wittes and Brittain (1990), *Statistics
in Medicine* 9(1-2), 65-72.

## Reported alongside the test, not part of the test

- **Curves.** Return and success curves for each task, drawn as the
  interquartile mean with 95% bootstrap bands.
- **Final-return differences**, labelled exploratory.
- **Speed.** Steps per second and hours for each side, for check 7.

## The pilot (exploratory, seeds 0 to 4)

The pilot ran 5 seeds a side, with the setup above. The success column gives
each side's mean of the metric. The last two columns give the seed count for
each side from the pilot's spread, under each candidate margin.

| Task | Success (C / Warp) | Seeds at ±5% of final return | Seeds at ±0.1 success |
|---|---|---|---|
| Door | 0.42 / 0.62 | 6,384 | 188 |
| Hammer | 0.18 / 0.36 | 13,165 | 200 |
| Pen | 0.54 / 0.59 | 1,692 | 11 |
| Relocate | 0.00 / 0.01 | 3,514 | none: no seed succeeds |

Welch's test detected no difference on any task, on either metric (p from
0.29 to 0.85). A 5-seed pilot cannot show equivalence. A standard deviation
measured on 5 seeds lies between 0.6 and 2.9 times the true value (95% interval,
4 degrees of freedom), so a seed count planned from the pilot could be off by
a factor between 0.36 and 8.3. The internal pilot replaces the planned count
with one measured on 50 seeds a side.
