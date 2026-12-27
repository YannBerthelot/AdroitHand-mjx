# What the Adroit models need from MJX and MuJoCo Warp

An audit of Gymnasium-Robotics 1.4.3's Adroit Hand models against MJX's JAX
physics and MuJoCo Warp, made before any task code (2026-12-27). The audit
covers MuJoCo 3.15.0 (gymnasium-mjx's ceiling) and 4.2.0 (the newest release).
Everything was measured on a Mac CPU, in float64 for C and MJX's JAX physics
and in float32 for Warp, since Warp refuses float64. The audit scripts are in
`tools/audit/`, and the scripts' outputs are in `tools/audit/results/`.

The reference throughout is Gymnasium-Robotics on C MuJoCo.

## Upstream facts, read from Gymnasium-Robotics 1.4.3

- **Ids.** `AdroitHandDoor-v2`, `AdroitHandHammer-v2`, `AdroitHandPen-v2` and
  `AdroitHandRelocate-v2` have dense rewards. The same names with `Sparse`
  (`AdroitHandDoorSparse-v2`, ...) pass `reward_type="sparse"`. Both variants
  load the same model.
- **Time limit.** `max_episode_steps` is 200 for all four tasks, Pen
  included. D4RL's pen used 100; Gymnasium-Robotics registers 200.
- **Timing.** `frame_skip` is 5 and the model's timestep is 0.002 s, so one
  environment step lasts 0.01 s.
- **Actions.** Each action is clipped to [-1, 1], then mapped onto each
  actuator's control range: `act_mean + a * act_rng`.
- **Actuator edits in the task code.** After loading the XML, every task sets
  the wrist actuators (`A_WRJ1` to `A_WRJ0`) to gain 10 and bias (0, -10, 0),
  and the finger actuators (`A_FFJ3` to `A_THJ0`) to gain 1 and bias
  (0, -1, 0). The arm actuators of Door, Hammer and Relocate keep the XML's
  gain 500 and bias -200.
- **Termination and info.** No task ever terminates. `info["success"]` is
  the sparse reward's goal test.
- **Resets.** The hand starts at the model's initial state with no noise.
  Every random draw moves the model, not the state:
  - Door moves the `frame` body: x in U(-0.3, -0.2), y in U(0.25, 0.35),
    z in U(0.252, 0.35).
  - Hammer moves the `nail_board` body: z in U(0.1, 0.25).
  - Pen turns the `target` body to `euler2quat(U(-1, 1), U(-1, 1), 0)`. Pen's
    reset also measures the pen's and the target's lengths, and the step's
    reward divides by those lengths.
  - Relocate moves the `Object` body (x in U(-0.15, 0.15), y in
    U(-0.15, 0.3)) and the `target` site (x and y in U(-0.2, 0.2), z in
    U(0.15, 0.35)).
- **Observations read more than the state.** Hammer's observation reads the
  touch sensor `S_nail` (clipped to [-1, 1]) and the hammer's Euler angles.
  The other observations read joint positions, body and site positions, and
  velocities.
- **Assets.** The XML files carry Vikash Kumar's Apache 2.0 licence. With
  meshes (22 MB) and textures (3.9 MB), the asset folder weighs 26 MB. No
  mesh takes part in collisions: the meshes are visual only.

## What the models use, and which physics supports each feature

| Feature | Adroit's models | MJX (JAX) | MuJoCo Warp |
|---|---|---|---|
| Solver | Newton, pyramidal cone, Euler, 20 iterations, 50 line-search iterations, tolerance 1e-8 | yes | yes |
| Noslip pass | `noslip_iterations="20"` in every model | **silently ignored** at 3.15 and 4.2 | **refused** at 3.15; supported from 4.0.1 |
| Joints | hinges and slides, almost all limited; damping, armature and friction loss on every degree of freedom | yes | yes |
| Tendons | 44 fixed tendons (joint wraps), all limited | yes | yes |
| Actuators | 24 to 30 position servos (joint transmission, fixed gain, affine bias) | yes | yes |
| Sensors | actuator force, joint position, touch on 21 box sites; Hammer adds a touch sensor on a cylinder site | box sites yes; **cylinder site fails** | loads; values not yet compared |
| Collision geoms | plane, box, capsule, cylinder, sphere; 0.5 mm margin on most geoms (1 mm per pair); 19 explicit pairs; condim 1, 3 and 4 | **no cylinder-on-box collider**; margin contacts lost on convex pairs | close to C except box on box |
| Equality constraints, flex, collision meshes | none | n/a | n/a |

The evidence for each row follows.

### The noslip pass

MJX's JAX physics never reads `noslip_iterations`: the word appears nowhere
in `mujoco/mjx/_src` at 3.15.0 or 4.2.0, so the pass is skipped without a
warning. MuJoCo Warp 3.15 raises at `put_model` ("noslip solver not
implemented"). From 4.0.1, Warp runs the dual noslip pass, except with the
discrete integrator; Adroit uses Euler. At 4.2.0, `put_model`
accepts all four models.

The pass matters. From 100 states Gymnasium reaches under random
actions, one C step with noslip against one without moved velocities by up
to 6.6 on Door (median 3.2e-2), 1.2e-2 on Pen, 4.4e-3 on Hammer and 2.8e-3
on Relocate (`noslip_gap.py`).

### Contacts, pair by pair

`pair_check.py` compares contacts on the Adroit models themselves, with the
models' own sizes, margins and explicit pairs. The check uses 200 poses per task: half come
from random-action episodes and half are hand poses drawn inside the joint
ranges. Each C contact is matched to the nearest contact of the same geom
pair. "Missing" counts C contacts with no match, and "extra" counts
active MJX contacts that match no C contact.

On MJX's JAX physics:

- **There is no cylinder-on-box collider** at 3.15 or 4.2, so `put_model`
  refuses Door, Hammer and Pen. Cylinder on box covers the hammer head and
  the pen resting on the table, the most frequent contacts of those two
  tasks under random actions. The check ran with an empty stand-in collider
  so that the other pairs could be measured.
- **Contacts inside the margin are lost on convex pairs.** MJX's convex
  colliders return distance 1.0 ("no contact") whenever a separating axis
  exists (`collision_convex.py`, `jp.where(has_separating_axis, 1.0, ...)`).
  C keeps every contact closer than the margin. The losses are large:
  - Relocate's ball resting on the table sits 1e-4 above the table, inside
    the 1 mm margin. C reports the contact and MJX drops the contact: sphere on box lost
    190 of 196 contacts at 3.15 and 199 of 203 at 4.2.
  - Hammer lost 97 of 163 capsule-on-box contacts.
  - Capsule on box and capsule on cylinder also add contacts that C does not
    make, with contact normals up to 1.0 to 1.4 away from C's.
  - Box on box adds 7 to 71 contacts per task and puts distances up to
    4.5e-2 away from C's.
- **Capsule on capsule** (finger on finger, the most frequent pair) has
  normals off by up to 7e-2. gymnasium-mjx's C-rule capsule colliders bring
  this pair to 8e-14 at 3.15.
- **One full step.** Relocate is the only model the JAX physics loads. There,
  one step lands up to 7.6 away from C in velocity (median 2e-2), with or
  without C's noslip. The four contact-free states match to 6e-14, so the
  smooth dynamics, tendons and friction loss are right. The worst state
  misses one finger-on-table contact that C keeps inside the margin
  (`diag_relocate.py`).

On MuJoCo Warp 4.2 (float32):

- Capsule on box, sphere on box and sphere on capsule match C within 2e-7 in
  distance.
- Cylinder on box is within 3.7e-4 in distance and 3.9e-2 in normal (Pen).
  Capsule on cylinder is within 2.7e-2 in normal.
- **Box on box drops contacts C makes:** 213 of 337 on Door and 35 of 53 on
  Relocate. These contacts are the palm boxes pressed 1 to 6 cm into the
  table or the door. C's box-box primitive clips the faces into up to 4
  contacts per pair; Warp makes 1 or 2. The cause is the dispatch, not a
  collider: C 4.2 always collides boxes with `mjraw_BoxBox`
  (`engine_collision_box.c`), while Warp 4.2 sends box pairs to Warp's convex
  solver unless native CCD is disabled (`collision_driver.py`,
  `_collision_table_pairs`). With Warp's box-box primitive selected, no
  contact is missing and distances match C within 1.3e-7
  (`collide_boxes_as_c` in `base.py`).
- **Capsule on capsule drops about one contact in ten** (21 to 37 per task).
  Every lost contact belongs to one pair, C_rfdistal against C_lfdistal.
  `adroit_assets.xml` declares the pair twice (lines 87 and 88). C collides
  each `<pair>` entry, so the pair makes two identical contacts. Warp keys
  explicit pairs by geom pair (`io.py`, `_nxn_pairid_contact`), so the
  second declaration overwrites the first. With one broadphase row added per
  overwritten declaration, no contact is missing
  (`collide_repeated_pairs` in `base.py`,
  `results/pairs-4.2-warp-repeated.txt`). MJX's JAX physics yields every
  entry, as C does.
- **At MuJoCo 4.0.1**, Warp's cylinder on box is
  worse than at 4.2. Warp adds contacts that C does not make (7 on Pen and 2
  on Door), with normals up to 1.1 away from C's (Pen) and distances up to
  6.3e-3 away (Door). Every other pair measures as at 4.2
  (`results/pairs-4.0.1-warp.txt`).

### Touch sensors

Finger touch sensors sit on box sites, and MJX supports box sites. Hammer's `S_nail`
sits on a cylinder site. MJX's touch sensor tests contact points with a ray
cast, and MJX's ray table has no cylinder entry (`ray.py`, 3.15 and 4.2), so
Hammer's forward pass fails at trace with a `KeyError` on geom type 5. The
check that Warp's touch values equal C's is still to do.

### Reset draws on MuJoCo Warp

Door's `frame`, Hammer's `nail_board` and Pen's `target` are bodies welded to
the world, and Relocate's `target` site sits on the world body. Every reset
moves these four, so the four poses differ per environment. metaworld-mjx
found that MuJoCo Warp computes the poses of geoms on world-welded bodies
once, in `make_data`, and keeps those poses afterwards (metaworld-mjx's
fix is `StaticGeoms.refresh`). The same will
hold here for the door frame and the nail board, whose geoms collide. A
check is still needed on whether site poses on world bodies are refreshed:
Pen's goal is read from the target's sites.

### Room for contacts

Under random actions, a world used at most 17 contacts and 97 constraint
rows. Grasping will need more. Warp's buffer size will be bounded from the
colliders, as metaworld-mjx does, rather than from random rollouts.

## Open questions

These need a decision before task code:

1. The MuJoCo version. Warp needs 4.0.1 or later for noslip. Warp's
   cylinder on box measures close to C at 4.2 and far at 4.0.1; 4.1 was not
   measured. Decided 2026-12-27: MuJoCo 4.2 only (`mujoco>=4.2,<4.3`).
2. How to bring MJX's JAX physics to C's rules. The gaps are the noslip
   pass, a cylinder-on-box collider, margin contacts on the convex pairs, a
   cylinder ray for the touch sensor, and the capsule fixes from
   gymnasium-mjx.
3. Warp's box-on-box and capsule-on-capsule losses are diagnosed above and
   fixed in the package. Each fix needs an upstream issue on MuJoCo Warp
   (drafts in `differences.md`), to post with the owner's go.
