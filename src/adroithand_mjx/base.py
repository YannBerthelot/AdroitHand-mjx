"""What every Adroit task shares: its state, Gymnasium-Robotics' reset and
step on MJX, the per-environment model fields a reset draws, and the random
keys of a reset, derived by name."""

import dataclasses
import zlib
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx
from mujoco.mjx.third_party.mujoco_warp import OverflowType

ASSETS = Path(__file__).parent / "assets" / "adroit_hand"

#: Set in every name's tag, so that no key derived by name is one that a
#: split or an index fold (which count up from 0) hands out.
NAMED_TAG_BIT = 0x80000000

#: MuJoCo Warp's contact buffer, shared by every world a program steps at
#: once, and the constraint rows of each world. Random actions used at most 17
#: contacts and 97 rows a world (docs/feature-audit.md); a grasp uses more.
#: The room check below raises rather than let Warp drop what does not fit.
WARP_CONTACTS_PER_WORLD = 64
WARP_WORLDS = 1024
WARP_ROWS = 1024


def derive_key(key: jax.Array, name: str) -> jax.Array:
    """The key named name, off key: the same in every process and the same
    as Ajax's and gymnasium-mjx's derive_key, so the draws match theirs."""
    return jax.random.fold_in(key, zlib.crc32(name.encode()) | NAMED_TAG_BIT)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class State:
    """A task's state between steps. The fields are those of
    mujoco_playground's State, so the playground adapter only copies them.
    ``info["model"]`` holds the model fields this environment's reset drew,
    and ``info`` any other value a reset fixes for the episode."""

    data: mjx.Data
    obs: jax.Array
    reward: jax.Array
    done: jax.Array
    metrics: dict[str, jax.Array]
    info: dict[str, Any]

    def replace(self, **changes: Any) -> "State":
        return dataclasses.replace(self, **changes)


# MuJoCo Warp's overflow bits for work dropped for lack of room, which leave
# the physics wrong (C MuJoCo grows its buffers instead). The solver's
# iteration limits (ITERATIONS, LS_ITERATIONS) are not among them: C stops
# at the same limits without a word. BADQACC, a qacc out of range, is left
# out too: C answers it by resetting the data, a separate question.
ROOM_OVERFLOWS = int(
    OverflowType.NEFC
    | OverflowType.NJMAX_NNZ
    | OverflowType.BROADPHASE
    | OverflowType.NARROWPHASE
    | OverflowType.CCD
    | OverflowType.HFIELD
    | OverflowType.EPA_HORIZON
    | OverflowType.CONTACT_MATCH
    | OverflowType.TACTILE
)


def stop_if_overflowed(
    contacts: jax.Array,
    contact_room: jax.Array,
    rows: jax.Array,
    row_room: jax.Array,
    dropped: jax.Array,
) -> None:
    """Raises, when the jitted program runs, if a step needed more contact
    slots than the shared buffer holds, a world more constraint rows than
    it has room for, or MuJoCo Warp flagged other work it dropped for lack
    of room (dropped: its overflow bits of ROOM_OVERFLOWS). The host callback
    runs only on a step that overflowed (one on every step cost Ajax's SAC
    38% of its speed in gymnasium-mjx)."""
    overflowed = (
        (jnp.max(contacts) > jnp.min(contact_room))
        | (jnp.max(rows) > jnp.min(row_room))
        | jnp.any(dropped)
    )

    def report(pending: jax.Array) -> jax.Array:
        jax.debug.callback(
            raise_overflow, contacts, contact_room, rows, row_room, dropped
        )
        return jnp.zeros_like(pending)

    jax.lax.while_loop(lambda pending: pending, report, overflowed)


def raise_overflow(contacts, contact_room, rows, row_room, dropped) -> None:
    if bits := int(np.bitwise_or.reduce(np.ravel(dropped))):
        kinds = [kind.name for kind in OverflowType if kind & bits and kind.name]
        raise ValueError(
            f"MuJoCo Warp dropped work for lack of room ({', '.join(kinds)}):"
            " step fewer environments at once."
        )
    if np.max(contacts) > np.min(contact_room):
        raise ValueError(
            f"MuJoCo Warp dropped contacts: a step needed {np.max(contacts)}"
            f" contact slots, and the buffer every world shares holds"
            f" {np.min(contact_room)}. Step fewer environments at once."
        )
    if np.max(rows) > np.min(row_room):
        raise ValueError(
            f"MuJoCo Warp dropped constraints: a world needed {np.max(rows)}"
            f" constraint rows and has room for {np.min(row_room)}."
        )


def quat_mul(a: jax.Array, b: jax.Array) -> jax.Array:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return jnp.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def quat_to_mat(q: jax.Array) -> jax.Array:
    q = q / jnp.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return jnp.stack(
        [
            jnp.stack(
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                axis=-1,
            ),
            jnp.stack(
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                axis=-1,
            ),
            jnp.stack(
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
                axis=-1,
            ),
        ],
        axis=-2,
    )


class StaticGeoms:
    """World poses of the geoms on bodies welded to the world, for MuJoCo
    Warp. Warp computes them once, in make_data, and skips them in
    kinematics (mujoco_warp smooth.py, _geom_local_to_global), so after a
    reset moves such a body (Door's frame, Hammer's nail board) its geoms
    would collide where the model first put them. refresh recomputes them from
    the drawn model. Ported from metaworld-mjx (mjx_env.StaticGeoms)."""

    def __init__(self, mj_model: mujoco.MjModel):
        static = (mj_model.body_weldid == 0) & (
            mj_model.body_mocapid[mj_model.body_rootid] == -1
        )
        # Body ids are topologically sorted: parents come before children.
        self.body_ids = [int(b) for b in np.nonzero(static)[0] if b > 0]
        self.parent_ids = [int(mj_model.body_parentid[b]) for b in self.body_ids]
        self.geom_ids = np.nonzero(static[mj_model.geom_bodyid])[0]
        self.geom_body_ids = mj_model.geom_bodyid[self.geom_ids]
        self.nbody = mj_model.nbody

    def refresh(self, model: mjx.Model, data: mjx.Data) -> mjx.Data:
        # Full float32 products: at JAX's default precision a GPU multiplies
        # in TF32 once resets are vmapped, which moved metaworld-mjx's safe by
        # 0.2 mm.
        highest = jax.lax.Precision.HIGHEST
        dtype = data.geom_xpos.dtype
        pos = jnp.zeros((self.nbody, 3), dtype=dtype)
        quat = jnp.zeros((self.nbody, 4), dtype=dtype).at[:, 0].set(1.0)
        for body, parent in zip(self.body_ids, self.parent_ids, strict=True):
            offset = jnp.matmul(
                quat_to_mat(quat[parent]), model.body_pos[body], precision=highest
            )
            pos = pos.at[body].set(pos[parent] + offset)
            quat = quat.at[body].set(quat_mul(quat[parent], model.body_quat[body]))
        geoms = jnp.asarray(self.geom_ids)
        body_quat = quat[self.geom_body_ids]
        geom_xpos = pos[self.geom_body_ids] + jnp.einsum(
            "gij,gj->gi",
            quat_to_mat(body_quat),
            model.geom_pos[geoms],
            precision=highest,
        )
        geom_xmat = quat_to_mat(quat_mul(body_quat, model.geom_quat[geoms]))
        return data.replace(
            geom_xpos=data.geom_xpos.at[geoms].set(geom_xpos),
            geom_xmat=data.geom_xmat.at[geoms].set(
                geom_xmat.reshape(data.geom_xmat[geoms].shape)
            ),
        )


def collide_repeated_pairs(mj_model: mujoco.MjModel, model: mjx.Model) -> mjx.Model:
    """Collide a geom pair once per ``<pair>`` that names it, as C does.

    C MuJoCo collides every explicit pair entry (engine_collision_driver.c,
    the predefined-pair merge), so a pair declared twice makes two contacts.
    MuJoCo Warp keys explicit pairs by geom pair (io.py, _nxn_pairid_contact):
    the last declaration overwrites the others and makes one contact. The
    Adroit models declare C_rfdistal against C_lfdistal twice. Two identical
    contact rows constrain like one row with half its regularisation, so one
    contact moves the fingers differently. This appends a broadphase row for
    each overwritten declaration, so Warp makes C's contacts; Warp takes the
    row count from the array (collision_driver.py, the NXN broadphase launch).

    A deliberate workaround, scoped to the NXN broadphase without sleep that
    these models use: drop it once a MuJoCo Warp release collides repeated
    pairs (docs/differences.md)."""
    impl = model._impl
    if mj_model.opt.enableflags & mujoco.mjtEnableBit.mjENBL_SLEEP:
        raise NotImplementedError("sleep orders Warp's pair rows by tree")
    if int(model.opt._impl.broadphase) != 0:  # BroadphaseType.NXN
        raise NotImplementedError("only the NXN broadphase walks the pair rows")
    geoms = np.asarray(impl.nxn_geom_pair_filtered)
    copies = []
    for pair in range(mj_model.npair):
        g = sorted((int(mj_model.pair_geom1[pair]), int(mj_model.pair_geom2[pair])))
        (kept,) = np.nonzero((np.sort(geoms, axis=1) == g).all(axis=1))
        if impl.nxn_pairid_filtered[kept[0], 0] != pair:
            copies.append((int(kept[0]), pair))
    if not copies:
        return model
    rows = np.asarray([row for row, _ in copies], np.intp)
    # The copy names its own pair and no collision sensor: Warp already runs
    # the sensor on the kept row.
    pair_ids = np.asarray([(pair, -1) for _, pair in copies], np.int32)
    fields = {
        "nxn_geom_pair_filtered": np.concatenate([geoms, geoms[rows]]),
        "nxn_pairid_filtered": np.concatenate([impl.nxn_pairid_filtered, pair_ids]),
    }
    if hasattr(impl, "nxn_geom_pair_body"):  # MuJoCo Warp 4.2's row bodies
        bodies = np.asarray(impl.nxn_geom_pair_body)
        fields["nxn_geom_pair_body"] = np.concatenate([bodies, bodies[rows]])
    return model.replace(_impl=impl.replace(**fields))


def collide_boxes_as_c(mj_model: mujoco.MjModel, model: mjx.Model) -> mjx.Model:
    """Collide two boxes with MuJoCo Warp's box-box primitive, as C does.

    C MuJoCo 4.2 collides boxes with its box-box primitive
    (engine_collision_box.c, mjraw_BoxBox). MuJoCo Warp 4.2 sends box pairs to
    its convex solver unless native CCD is disabled (collision_driver.py,
    _collision_table_pairs), and makes 1 or 2 contacts where C makes 4: the
    Adroit palm boxes pressed into the table or the door. Disabling native
    CCD on the Warp model only selects that primitive here: the flag's other
    use in Warp, speculative contacts, is off in these models.

    A deliberate workaround: drop it once a MuJoCo Warp release dispatches
    box pairs as C does (docs/differences.md)."""
    if mj_model.opt.enableflags & mujoco.mjtEnableBit.mjENBL_SPECULATIVE:
        raise NotImplementedError(
            "Warp's native-CCD flag also gates speculative contacts"
        )
    flags = model.opt.disableflags | mujoco.mjtDisableBit.mjDSBL_NATIVECCD
    return model.replace(opt=model.opt.replace(disableflags=flags))


class AdroitTask:
    """A Gymnasium-Robotics Adroit Hand task: its model file, the actuator
    edits its constructor makes, and its reset and step.

    A step clips the action to [-1, 1], maps it onto each actuator's control
    range and runs frame_skip physics steps, as the task's step and
    MujocoEnv.do_simulation do. No task terminates: ``done`` stays 0, and the
    time limit (``episode_length``, from Gymnasium-Robotics' registry) is the
    caller's to apply, as Gymnasium's TimeLimit wrapper does.
    """

    xml_file: str
    frame_skip = 5
    episode_length = 200

    def __init__(self, reward_type: str = "dense", physics: str = "warp"):
        if reward_type.lower() not in ("dense", "sparse"):
            raise ValueError(
                f"Unknown reward type, expected `dense` or `sparse` but got {reward_type}"
            )
        if physics == "jax":
            raise NotImplementedError(
                "MJX's JAX physics departs from C MuJoCo on the Adroit models: it"
                " skips their noslip pass, has no cylinder-on-box collider, and"
                " drops contacts inside the geoms' margins"
                " (docs/feature-audit.md). Use physics='warp' until"
                " adroithand-mjx gives it C MuJoCo's rules."
            )
        if physics != "warp":
            raise ValueError(f"Unknown physics {physics!r}; use 'warp'.")
        self.physics = physics
        self.sparse_reward = reward_type.lower() == "sparse"
        self.xml_path = str(ASSETS / self.xml_file)
        self.mj_model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.edit_actuators(self.mj_model)
        model = mjx.put_model(self.mj_model, impl=physics)
        model = collide_repeated_pairs(self.mj_model, model)
        self.mjx_model = collide_boxes_as_c(self.mj_model, model)
        self.static_geoms = StaticGeoms(self.mj_model)
        self.sim_dt = float(self.mj_model.opt.timestep)
        self.dt = self.sim_dt * self.frame_skip
        self.action_size = self.mj_model.nu
        ctrlrange = jnp.asarray(self.mj_model.actuator_ctrlrange)
        self.act_mean = jnp.mean(ctrlrange, axis=1)
        self.act_rng = 0.5 * (ctrlrange[:, 1] - ctrlrange[:, 0])
        # Gymnasium's init_qpos and init_qvel: the state mj_resetData restores.
        self.init_qpos = jnp.asarray(self.mj_model.qpos0)
        self.init_qvel = jnp.zeros(self.mj_model.nv)

    @staticmethod
    def edit_actuators(model: mujoco.MjModel) -> None:
        """The task constructors' "change actuator sensitivity": the wrist
        actuators get gain 10 and bias (0, -10, 0), the finger actuators gain
        1 and bias (0, -1, 0)."""
        for first, last, gain in (("A_WRJ1", "A_WRJ0", 10), ("A_FFJ3", "A_THJ0", 1)):
            rows = slice(model.actuator(first).id, model.actuator(last).id + 1)
            model.actuator_gainprm[rows, :3] = np.array([gain, 0, 0])
            model.actuator_biasprm[rows, :3] = np.array([0, -gain, 0])

    def object_id(self, kind: str, name: str) -> int:
        """The id of a body, site, joint or sensor of the model, by name."""
        return int(getattr(self.mj_model, kind)(name).id)

    @property
    def observation_size(self) -> int:
        return jax.eval_shape(self.reset, jax.random.key(0)).obs.shape[-1]

    def uniform(self, key: jax.Array, low: float, high: float) -> jax.Array:
        return jax.random.uniform(key, (), minval=low, maxval=high)

    def draw_model(self, key: jax.Array) -> dict[str, jax.Array]:
        """The task's reset_model draws: the model fields it changes."""
        raise NotImplementedError

    def model_from_state_dict(
        self, fields: dict[str, jax.Array], state_dict: dict[str, jax.Array]
    ) -> dict[str, jax.Array]:
        """The model fields the task's set_env_state writes from state_dict."""
        raise NotImplementedError

    def episode_info(self, model: mjx.Model, data: mjx.Data) -> dict[str, jax.Array]:
        """Values the reset measures for the episode (Pen's lengths)."""
        del model, data
        return {}

    def observe(self, data: mjx.Data, info: dict[str, Any]) -> jax.Array:
        raise NotImplementedError

    def outcome(
        self, data: mjx.Data, info: dict[str, Any]
    ) -> tuple[jax.Array, jax.Array]:
        """The step's reward and success flag (Gymnasium's info["success"])."""
        raise NotImplementedError

    def model(self, info: dict[str, Any]) -> mjx.Model:
        return self.mjx_model.replace(**info["model"])

    def set_state(
        self, info: dict[str, Any], data: mjx.Data, qpos: jax.Array, qvel: jax.Array
    ) -> mjx.Data:
        """Gymnasium's set_state, with the model info holds: the state, then
        mj_forward."""
        model = self.model(info)
        data = self.static_geoms.refresh(model, data)
        qpos, qvel = qpos.astype(data.qpos.dtype), qvel.astype(data.qvel.dtype)
        data = mjx.forward(model, data.replace(qpos=qpos, qvel=qvel))
        self.check_warp_room(data, self.warp_room_used(data))
        return data

    def reset(self, key: jax.Array) -> State:
        info: dict[str, Any] = {
            "model": self.draw_model(derive_key(key, "reset_model"))
        }
        data = mjx.make_data(
            self.mj_model,
            impl=self.physics,
            naconmax=WARP_CONTACTS_PER_WORLD * WARP_WORLDS,
            njmax=WARP_ROWS,
        )
        data = self.set_state(info, data, self.init_qpos, self.init_qvel)
        info.update(self.episode_info(self.model(info), data))
        zero = jnp.zeros(())
        return State(
            data, self.observe(data, info), zero, zero, {"success": zero}, info
        )

    def set_env_state(self, state: State, state_dict: dict[str, Any]) -> State:
        """The task's set_env_state: the model fields and the state that
        state_dict gives (the keys of Gymnasium-Robotics' get_env_state).
        Gymnasium-Robotics' reset(options={"initial_state_dict": d}) is
        set_env_state(reset(key), d); like there, Pen keeps the lengths its
        reset measured."""
        fields = self.model_from_state_dict(state.info["model"], state_dict)
        info = {**state.info, "model": fields}
        qpos, qvel = jnp.asarray(state_dict["qpos"]), jnp.asarray(state_dict["qvel"])
        data = self.set_state(info, state.data, qpos, qvel)
        return state.replace(data=data, obs=self.observe(data, info), info=info)

    def physics_step(
        self, model: mjx.Model, data: mjx.Data, ctrl: jax.Array
    ) -> mjx.Data:
        def substep(carry: tuple, _: None) -> tuple[tuple, None]:
            data, used = carry
            data = mjx.step(model, data.replace(ctrl=ctrl))
            # Warp's counters hold only the latest substep: keep the most any
            # substep used, and check once per step.
            return (data, self.warp_room_used(data, used)), None

        carry = (data, self.warp_room_used(data))
        data, used = jax.lax.scan(substep, carry, None, self.frame_skip)[0]
        self.check_warp_room(data, used)
        return data

    def warp_room_used(self, data: mjx.Data, most: tuple = ()) -> tuple:
        warp = data._impl  # MJX's MuJoCo Warp fields: counters and capacities
        used = (jnp.maximum(warp.nacon, warp.ncollision), warp.nefc)
        if not most:
            return used
        return (jnp.maximum(used[0], most[0]), jnp.maximum(used[1], most[1]))

    def check_warp_room(self, data: mjx.Data, used: tuple) -> None:
        warp = data._impl
        # The flags of a world last until its next reset: those at the end of
        # the step cover all its substeps.
        dropped = warp.overflow & ROOM_OVERFLOWS
        stop_if_overflowed(used[0], warp.naconmax, used[1], warp.njmax, dropped)

    def step(self, state: State, action: jax.Array) -> State:
        action = jnp.clip(action, -1.0, 1.0)
        ctrl = self.act_mean + action * self.act_rng  # mean center and scale
        data = self.physics_step(self.model(state.info), state.data, ctrl)
        reward, success = self.outcome(data, state.info)
        return state.replace(
            data=data,
            obs=self.observe(data, state.info),
            reward=reward,
            done=jnp.zeros_like(reward),
            metrics={"success": success.astype(reward.dtype)},
        )
