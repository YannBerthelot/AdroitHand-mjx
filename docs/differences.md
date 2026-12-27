# Where adroithand-mjx departs from Gymnasium-Robotics

The reference is Gymnasium-Robotics 1.4.3 (Gymnasium 1.4.0) on C MuJoCo
4.2.0. The package runs MJX 4.2.0 with MuJoCo Warp (warp 1.20.0) in float32.
Every number below was measured on Warp's CPU backend on a Mac; the same
checks on a GPU are still to run. Each entry gives a difference, the cause of the
difference, the measured size and the status. The tools are in `tools/audit/` and the
checks in `tests/`.

The one-step check (`tests/test_tasks.py`) starts both sides from the same
100 states, reached under random actions, takes one step with the same
action, and compares the observation and the reward. The check's float32
tolerance is 1e-3.

| Task | Largest observation gap before the fixes | After | States over 1e-3 |
|---|---|---|---|
| Door | 4.1e-3 | 2.9e-5 | 0 |
| Hammer | 1.19e-3 | 1.65e-4 | 0 |
| Pen | 1.26e-2 | 1.26e-2 | 4 (2 where C is settled, an expected failure) |
| Relocate | 5.7e-4 | 7.2e-7 | 0 |

The sparse variants give the same observation gaps. Rewards differ by at most
1.2e-6 (dense) and 1.5e-9 (sparse).

## Fixed in the package

### A geom pair declared twice (MuJoCo Warp)

`adroit_assets.xml` declares the pair C_rfdistal against C_lfdistal twice
(lines 87 and 88). C collides every `<pair>` entry and makes two identical
contacts. Warp keys explicit pairs by geom pair, so the second declaration
overwrites the first and Warp makes one contact. Two identical frictionless
rows constrain like one row with half the regularisation, so the fingers
move differently.

- Size: about one capsule-on-capsule contact in ten was missing (21 to 37 in
  200 poses per task). The pair caused the Door, Hammer and Relocate gaps in
  the table above.
- Fix: `collide_repeated_pairs` appends one broadphase row per overwritten
  declaration. Afterwards no contact is missing.
- Test: `test_a_pair_declared_twice_makes_two_contacts_as_in_c`, passing at MuJoCo
  4.2 (and at 4.0.1, below the supported range).
- Status: a deliberate workaround, to drop once a Warp release collides
  repeated pairs. Upstream issue drafted below, not posted.

### Box on box (MuJoCo Warp)

C 4.2 collides two boxes with C's box-box primitive. The primitive clips the
faces into up to 8 contacts. Warp 4.2 sends box pairs to Warp's convex
solver unless native CCD is disabled, and Warp then makes 1 or 2 contacts
where C makes 4. The
affected contacts are the palm boxes pressed into the table or the door.

- Size: 213 of 337 box-box contacts missing on Door and 35 of 53 on Relocate
  (200 poses per task). Only 1 of the 100 one-step states of Door has such a
  contact, so the table above barely samples this departure.
- Fix: `collide_boxes_as_c` disables native CCD on the Warp model only. The
  flag selects Warp's box-box primitive. Afterwards no contact is missing
  and distances match C within 1.3e-7. In Warp the flag also gates
  speculative contacts. The Adroit models leave speculative contacts off,
  and `collide_boxes_as_c` refuses a model that turns speculative contacts
  on.
- Test: `test_boxes_make_the_contacts_of_c_box_box_primitive`, passing at MuJoCo
  4.2 (and at 4.0.1, below the supported range).
- Status: a deliberate workaround, to drop once Warp dispatches box pairs as
  C does. Upstream issue drafted below, not posted.

### Geoms on bodies welded to the world (MuJoCo Warp)

Warp computes the poses of geoms on world-welded bodies once, in
`make_data`. Door's frame and Hammer's nail board move at every reset, so
the frame's and the board's geoms would collide at the poses the model
first gave the geoms. `StaticGeoms` (ported from metaworld-mjx) recomputes
the geom poses after each reset. Without the refresh, the reset tests of
Door and Hammer fail at a tolerance of 1e-5.

## Known: Pen's one-step gap

Pen's largest one-step gap is 1.26e-2, on the pen's angular velocity. Every
contact involved pairs the pen, a cylinder, with another geom. Both C and
Warp hand cylinder pairs to a convex solver (GJK and EPA). EPA stops at a
tolerance (`ccd_tolerance`, 1e-6 in these models), so on curved shapes the
contact normal is only approximate. Three measurements separate the
sources (`tools/audit`, one step from the same 100 states):

| State | C at tolerance 1e-12 against C at 1e-6 | Warp against C at 1e-6 | Warp against C at 1e-12 |
|---|---|---|---|
| 0 | 4.9e-3 | 1.3e-2 | 1.7e-2 |
| 4 | 1.2e-2 | 1.2e-2 | 5.3e-4 |
| 6 | 1.9e-8 | 6.2e-4 | 6.2e-4 |
| 7 | 3.0e-7 | 1.0e-3 | 1.0e-3 |
| 36 | 1.4e-7 | 1.3e-3 | 1.3e-3 |

- **C's own tolerance.** Tightening C's tolerance moves C's step by up to
  1.2e-2 (state 4), as much as Warp's largest gap. At state 4, Warp lands
  within 5.3e-4 of the tighter C result.
- **Thumb on pen (capsule on cylinder), state 0.** C's normals agree to
  1.4e-5 between the two tolerances, but Warp's normal for C_thproximal is
  1e-3 away from C's.
- **Pen on table (cylinder on box), states 6, 7 and 36.** C is settled
  there, and Warp's gap does not change with Warp's tolerance.

Changing Warp's tolerance does not close the gap: at 1e-8 (200 iterations)
state 0 drops to 1.0e-3 but state 4 stays at 1.2e-2, and at 1e-7 state 4
grows to 5.6e-2. Warp keeps C's tolerance.

The one-step check now leaves out the states where C is unsettled: where
C's step moves by more than 1e-6 between tolerances 1e-6 and 1e-12 (the
owner's decision). The statistical checks cover those states. The check
leaves out 19 of Pen's 100 states and 2 of Door's. On the settled states,
Pen still fails on states 7 and 36, at 1.0e-3 and 1.27e-3, where the pen
rests on the table at one rim point. The check marks Pen as an expected
failure (the owner's decision), and only while every failing state has a
cylinder-on-box contact in C's step. A Pen run with no failing state fails
the check, so the exception goes once Warp's contact matches C's.

On the pair audit's 200 Pen poses, the pen-on-box contacts agree with C in
count on all 133 pen-and-box pairs, and in distance within 8e-7 on all but
one:

- With the pen standing on one cap (tilted 4 degrees from vertical), both
  sides clip the same 16-sided cap polygon, but two of the four contacts sit
  on neighbouring rim vertices: 4.5 mm and 3.7e-4 in depth from C's.
- With the pen tilted 15 to 65 degrees and touching the table at one rim
  point, Warp's contact sits up to 1.6e-4 from C's along the rim, at the
  same distance.

The rim contacts trace back to float32 in Warp's GJK, measured on a
two-geom model with the pen's size, tilted above a box inside the margin:

- C and Warp take the same path: inside the margin, both run GJK as a
  distance query on the shapes stripped of the margins, then move the
  witness points out by the margins. The support functions match.
- C's contact sits within 3.5e-7 of the exact lowest rim point. Warp's sits
  up to 1.35e-4 away, and the same at the world origin as 0.3 m from the
  origin. Warp reaches the same answer after 12 iterations as after 200, at
  tolerance 1e-6 or 1e-8, with or without multi-contact.
- Warp's error follows the box's size. With the contact centred on the
  box's face, Warp is 7e-6 to 2.8e-5 from the exact point on a box of half-size 0.2 m,
  and within 1e-7 on a 2 cm or 5 mm box.

The box's support points are the box's corners, up to 0.3 m from the
contact on that box, and up to 0.6 m on Pen's table (half-size 0.45 m). GJK
mixes those corners with rim points about 1e-4 apart, and float32 cannot
resolve the remaining progress. Along a curved rim the distance changes
only at second order, so the contact point slides. Moving the computation
to coordinates relative to the geoms leaves the corners as far away, so
geom-relative coordinates would not close the gap. The cap case, where two
of four contacts land on neighbouring vertices, may follow from the same
normal error; that link is not measured yet.

## Whole episodes under one policy

The episode check (`tests/test_episodes.py`) runs both sides under uniform
random actions for the registry's 200 steps, with separate draws on each
side.
Equivalence is TOST at alpha 0.05: Welch's 90% interval of the difference
must lie inside the margin, 5% of C's mean return for dense returns and 5
percentage points for success rates. Episode counts give 80% power when the
sides do not differ (the owner's rule).

| Task | Episodes a side | Return, Warp minus C (90% interval) | Margin | Success, Warp and C |
|---|---|---|---|---|
| Door | 100 | 0.16 (0.007 to 0.32) | 2.83 | 0 and 0 |
| Hammer | 100 | 0.90 (-0.30 to 2.1) | 13.8 | 0 and 0 |
| Pen | 1,000 | 11.2 (-7.9 to 30.4) | 34.0 | 0.088 and 0.083 |
| Relocate | 1,500, then 8,000 fresh | 0.26 (-0.135 to 0.656), then -0.001 (-0.167 to 0.169) | 0.302, then 0.300 | 0.003 and 0.003, then 0.0021 and 0.0018 |

All four dense tasks are equivalent, and every success rate is within 0.03.
The sparse variants share the physics: Door Sparse and Hammer Sparse return
-20 on both sides (to float32 rounding), and Pen Sparse's and Relocate Sparse's success
rates match as above.

On Relocate, the first 1,500 episodes decided nothing: the interval
covered 0 and crossed the margin. Relocate's returns are heavy-tailed: the rare episodes
that lift the ball earn bonuses of 1 to 31 a step, and the cv over 1,500 C
episodes is 1.06 (0.78 on the first 100). A confirmatory run of 8,000 fresh
episodes a side was written down before the run
(`tools/audit/results/relocate-check5-confirm.md`), and that run confirms
equivalence.

An exploratory lead from the first runs: Warp's mean return sat above C's
on all four dense tasks, and Door's interval excluded 0, a gap of 0.3% of
C's mean. On Relocate's fresh episodes the gap is -0.001, so the lead holds
at most for Door, Hammer and Pen, and has not been tested on fresh data.

## Trajectory drift

`tools/audit/drift.py` starts both sides from the same reset (with C's warm
start) and feeds both the same uniform random actions for 200 steps, from 10
starts. Warp runs in float32, so the 1e-9 bound that the float64 JAX port
will face cannot apply; on Warp the drift is a report (the owner's decision).
Two C-only runs put the drift in scale: C from a start moved by 1e-7 (the
size of float32 rounding) and C at convex-solver tolerance 1e-12.

| Task | Steps with a contact | Warp, gap at step 200 | C moved by 1e-7 | C at tolerance 1e-12 |
|---|---|---|---|---|
| Door | 53% | 1.4e-5 (3 of 10 starts past 1e-3) | 6.9e-7 (1 of 10) | 7.4e-7 (0 of 10) |
| Hammer | 99% | 2.5e-6 (0 of 10) | 1.8e-7 (0 of 10) | 0 (0 of 10) |
| Pen | 92% | 3.2e-2 (9 of 10) | 1.6e-3 (6 of 10) | 9.7e-3 (10 of 10) |
| Relocate | 97% | 1.1e-5 (0 of 10) | 1.8e-7 (0 of 10) | 0 (0 of 10) |

Gaps are the largest qpos difference from C at the model's settings, as the
median over the 10 starts. Pen's motion is chaotic: C's own change of
tolerance passes 1e-3 on every start, near step 66, and Warp passes 1e-3
near step 65. Hammer and Relocate stay below 1e-3 on every start. Door
diverges on 3 starts under Warp and on 1 under the 1e-7 move, so Door has a
sensitive stretch that Warp's float32 crosses more often (an exploratory
reading of 10 starts). Over the contact-free steps, the gap grows by a
median factor of 1.06 a step on Pen and 1.02 on Relocate, and shrinks
(0.97) on Door.

## Upstream behaviour the package reproduces

- **Relocate's state round trip.** Gymnasium-Robotics' `get_env_state`
  reads the object's position from `data.xpos`. After `mj_step`,
  `data.xpos` still holds the pose from before the last substep's
  integration. `set_env_state`
  rebuilds `body_pos` from that pose, so a round trip moves a moving object
  by one substep's travel: 7.9e-3 on the one-step check before the tests
  transferred states exactly. The package's `set_env_state` translates the
  upstream code line by line; the tests place the object from `body_pos`
  and the slide joints instead (`tests/conftest.py`, `exact_env_state`).
- **Pen's time limit is 200 steps**, like the other three tasks
  (Gymnasium-Robotics' registry), not 100.

## Float32 rotations

Hammer's observation holds the hammer's Euler angles (`quat2euler`).
Near a pitch of plus or minus pi/2 the angles are ill-conditioned, and the
float32 translation departs from the float64 original by about 1.5e-7
divided by the distance to pi/2 (measured: 1.5e-6 at 0.1 rad, 1.6e-3 at
1e-4 rad, 1.5e-2 at 1e-5 rad). Closer than 1e-6 rad, roll and yaw trade off,
and the float32 result can take the other branch, up to pi away after
wrapping. Hammer's one-step states stay below 1.65e-4.

## By design

- Reset draws follow Gymnasium-Robotics' distributions, not
  Gymnasium-Robotics' random stream (checked by bounds and moments on 512 draws per task).
- No task terminates, and the 200-step time limit is the caller's.
- Warp's contact and constraint buffers have a fixed size. A step that
  would overflow the buffers raises an error instead of dropping contacts.
- MJX's JAX physics is refused (`physics="jax"`) until the package gives the
  JAX physics C's rules (`feature-audit.md`).

## Upstream issue drafts (MuJoCo Warp, not posted)

**A geom pair declared twice in `<contact>` makes one contact, C makes two.**
C collides each `<pair>` entry (`engine_collision_driver.c`, the merge of
predefined pairs), so a pair declared twice yields two contacts.
`_nxn_pairid_contact` in `io.py` maps each geom pair to one pair id, and a
later declaration overwrites an earlier one. Reproduction: two crossing
capsules with the same `<pair>` twice; `mj_forward` gives `ncon == 2`, MJX
Warp gives 1. Seen in Gymnasium-Robotics' Adroit models.

**Box pairs go to the convex solver, while C uses a box-box primitive.**
C 4.2's collision table maps box-box to `mjc_BoxBox` unconditionally. Warp's
`MJ_COLLISION_TABLE` maps box-box to `CONVEX` unless `mjDSBL_NATIVECCD` is
set. For a box tilted 10 degrees and 4.5 cm deep in a slab, C makes 4
contacts and Warp makes 2; with the flag set, Warp's primitive makes C's 4
at the same distances.

**A cylinder's rim contact on a large box slides along the rim in float32.**
Inside the margin, GJK runs as a distance query on the shapes stripped of
the margins. For a cylinder of radius 1.5 cm tilted 20 degrees, 0.5 mm above
a box of half-size 0.2 m, C's contact sits within 1.5e-7 of the exact lowest
rim point. Warp's sits 7e-6 to 1.35e-4 away, depending on the tilt and on
where the contact falls on the box's face. Warp's error does not change with
`ccd_tolerance` (1e-6 or 1e-8), `ccd_iterations` (12 to 200), multi-contact
or the distance from the world origin. On a box of half-size 2 cm Warp is
within 1e-7. The box's support points are corners up to 0.3 m away, and the
float32 simplex cannot resolve progress of about 1e-4 between those
corners and the rim. In
Gymnasium-Robotics' Pen, the pen resting on the table moves Warp's one step
by up to 1.3e-3 from C's.
