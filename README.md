# adroithand-mjx

Gymnasium-Robotics' Adroit Hand tasks (Door, Hammer, Pen and Relocate, with
dense and sparse rewards) in JAX, on MuJoCo Warp through MJX. The model files
are Gymnasium-Robotics' own, byte for byte, and each task's reset, step,
reward and observation are translated line by line from Gymnasium-Robotics
1.4.3. A task's reset and step are pure JAX functions, so a batch of
environments runs as one jitted, vmapped program.

## Install

The package is not on PyPI yet. The package needs Python 3.12 or later and
MuJoCo 4.2:

```bash
pip install git+https://github.com/YannBerthelot/AdroitHand-mjx
```

## Use

```python
import jax

import adroithand_mjx

task = adroithand_mjx.make("AdroitHandDoor-v2")
reset, step = jax.jit(jax.vmap(task.reset)), jax.jit(jax.vmap(task.step))

state = reset(jax.random.split(jax.random.key(0), 4))
actions = jax.random.uniform(
    jax.random.key(1), (4, task.action_size), minval=-1.0, maxval=1.0
)
state = step(state, actions)
print(state.obs.shape, state.reward, state.metrics["success"])
```

`adroithand_mjx.TASKS` lists Gymnasium-Robotics' eight v2 task ids.
Actions lie in [-1, 1], as in Gymnasium-Robotics. No Adroit task
terminates, so `state.done` stays 0. The time limit,
`task.episode_length` (200 steps, from Gymnasium-Robotics' registry), is the
caller's to apply. A reset draws from the same distributions as
Gymnasium-Robotics' reset, but not from the same random stream.

The physics is MuJoCo Warp, in float32. `physics="jax"` (MJX's own JAX
physics) raises an error for now: on these models MJX's JAX physics lacks
features that C MuJoCo uses, such as the noslip pass and cylinder-on-box
contacts (`docs/feature-audit.md`).

## How close the package is to Gymnasium-Robotics

The tests compare the package with Gymnasium-Robotics on C MuJoCo 4.2.
`docs/differences.md` gives every departure, the departure's cause and the
measured size. In short, on Warp's CPU backend:

- One step from 100 shared states agrees within 1e-3 on Door, Hammer and
  Relocate. On Pen, four states exceed the bound. On two of the four, C's
  own step moves as much when C's solver tolerance tightens. The other two,
  at up to 1.3e-3, come from a float32 limit in Warp's contact search.
- The package fixes two Warp departures in the package's models, a pair declared
  twice and box-on-box contacts, so those pairs make the contacts C makes.
- Resets give Gymnasium-Robotics' first observation for the same draw, and
  the draws follow the reset's distributions.
- Whole episodes under a random policy give returns equivalent within 5%
  (TOST) on all four dense tasks, and success rates within 0.03.

The checks on a GPU, and learning curves of trained agents, are still to
come.

## License

The code is under the MIT licence (`LICENSE`). The model files and meshes
come from Gymnasium-Robotics under the Apache License 2.0
(`LICENSES/Gymnasium-Robotics.txt`, `LICENSES/Apache-2.0.txt`).
