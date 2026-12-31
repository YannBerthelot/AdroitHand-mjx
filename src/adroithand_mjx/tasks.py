"""Gymnasium-Robotics' Adroit Hand tasks, stepped by MJX.

Each task loads Gymnasium-Robotics' own model file unchanged
(assets/adroit_hand, Gymnasium-Robotics 1.4.3; the models are Vikash
Kumar's, Apache 2.0) and translates the step, observation, reward and reset
of gymnasium_robotics/envs/adroit_hand/adroit_<task>.py, with the same
defaults. Dense and sparse rewards share each task; the ids with "Sparse"
pass reward_type="sparse", as Gymnasium-Robotics' registry does.

The random draws follow Gymnasium-Robotics' distributions, not its
generator's stream: a reset is a sample of the same initial-state
distribution.
"""

from typing import Any

import jax.numpy as jnp

from adroithand_mjx.base import AdroitTask, derive_key
from adroithand_mjx.rotations import euler2quat, quat2euler


class Door(AdroitTask):
    """adroit_door.py: open the door by its latch and handle. Success: the
    hinge opens past 1.35 rad."""

    xml_file = "adroit_door.xml"

    def __init__(self, reward_type: str = "dense", physics: str = "warp"):
        super().__init__(reward_type, physics)
        # Gymnasium-Robotics indexes qpos with the hinge's dof address; every
        # joint here is a hinge or a slide, so the two addresses agree.
        self.door_hinge_addrs = int(
            self.mj_model.jnt_dofadr[self.object_id("joint", "door_hinge")]
        )
        self.grasp_site_id = self.object_id("site", "S_grasp")
        self.handle_site_id = self.object_id("site", "S_handle")
        self.door_body_id = self.object_id("body", "frame")

    def draw_model(self, key):
        x, y, z = (derive_key(key, f"door_{axis}") for axis in "xyz")
        position = jnp.stack(
            [
                self.uniform(x, -0.3, -0.2),
                self.uniform(y, 0.25, 0.35),
                self.uniform(z, 0.252, 0.35),
            ]
        )
        body_pos = self.mjx_model.body_pos.at[self.door_body_id].set(position)
        return {"body_pos": body_pos}

    def model_from_state_dict(self, fields, state_dict):
        door_body_pos = jnp.asarray(state_dict["door_body_pos"])
        return {"body_pos": fields["body_pos"].at[self.door_body_id].set(door_body_pos)}

    def observe(self, data, info):  # noqa: ARG002 (shared signature)
        qpos = data.qpos
        handle_pos = data.site_xpos[self.handle_site_id]
        palm_pos = data.site_xpos[self.grasp_site_id]
        door_pos = qpos[self.door_hinge_addrs]
        door_open = jnp.where(door_pos > 1.0, 1.0, -1.0)
        latch_pos = qpos[-1]
        return jnp.concatenate(
            [
                qpos[1:-2],
                latch_pos[None],
                door_pos[None],
                palm_pos,
                handle_pos,
                palm_pos - handle_pos,
                door_open[None],
            ]
        )

    def outcome(self, data, info):  # noqa: ARG002 (shared signature)
        goal_distance = data.qpos[self.door_hinge_addrs]
        goal_achieved = goal_distance >= 1.35
        if self.sparse_reward:
            return jnp.where(goal_achieved, 10.0, -0.1), goal_achieved
        handle_pos = data.site_xpos[self.handle_site_id]
        palm_pos = data.site_xpos[self.grasp_site_id]
        # get to handle
        reward = -0.1 * jnp.linalg.norm(palm_pos - handle_pos)
        # open door
        reward += -0.1 * (goal_distance - 1.57) * (goal_distance - 1.57)
        # velocity cost
        reward += -1e-5 * jnp.sum(data.qvel**2)
        # bonus reward
        reward += jnp.where(goal_distance > 0.2, 2.0, 0.0)
        reward += jnp.where(goal_distance > 1.0, 8.0, 0.0)
        # environment completed
        reward += jnp.where(goal_distance > 1.35, 10.0, 0.0)
        return reward, goal_achieved


class Hammer(AdroitTask):
    """adroit_hammer.py: pick up the hammer and drive the nail into the
    board. Success: the nail within 1 cm of its goal."""

    xml_file = "adroit_hammer.xml"

    def __init__(self, reward_type: str = "dense", physics: str = "warp"):
        super().__init__(reward_type, physics)
        self.target_obj_site_id = self.object_id("site", "S_target")
        self.S_grasp_site_id = self.object_id("site", "S_grasp")
        self.obj_body_id = self.object_id("body", "Object")
        self.tool_site_id = self.object_id("site", "tool")
        self.goal_site_id = self.object_id("site", "nail_goal")
        self.target_body_id = self.object_id("body", "nail_board")
        # Gymnasium-Robotics reads sensordata at the sensor's id; S_nail is
        # the first sensor and has one value, so id and address agree.
        self.nail_sensor_id = self.object_id("sensor", "S_nail")

    def draw_model(self, key):
        height = self.uniform(derive_key(key, "board_z"), 0.1, 0.25)
        body_pos = self.mjx_model.body_pos.at[self.target_body_id, 2].set(height)
        return {"body_pos": body_pos}

    def model_from_state_dict(self, fields, state_dict):
        board_pos = jnp.asarray(state_dict["board_pos"])
        return {"body_pos": fields["body_pos"].at[self.target_body_id].set(board_pos)}

    def observe(self, data, info):  # noqa: ARG002 (shared signature)
        qp = data.qpos
        qv = jnp.clip(data.qvel, -1.0, 1.0)
        obj_pos = data.xpos[self.obj_body_id]
        obj_rot = quat2euler(data.xquat[self.obj_body_id])
        palm_pos = data.site_xpos[self.S_grasp_site_id]
        target_pos = data.site_xpos[self.target_obj_site_id]
        nail_impact = jnp.clip(data.sensordata[self.nail_sensor_id], -1.0, 1.0)
        return jnp.concatenate(
            [
                qp[:-6],
                qv[-6:],
                palm_pos,
                obj_pos,
                obj_rot,
                target_pos,
                nail_impact[None],
            ]
        )

    def outcome(self, data, info):  # noqa: ARG002 (shared signature)
        hamm_pos = data.xpos[self.obj_body_id]
        palm_pos = data.site_xpos[self.S_grasp_site_id]
        head_pos = data.site_xpos[self.tool_site_id]
        nail_pos = data.site_xpos[self.target_obj_site_id]
        goal_pos = data.site_xpos[self.goal_site_id]
        goal_distance = jnp.linalg.norm(nail_pos - goal_pos)
        goal_achieved = goal_distance < 0.01
        if self.sparse_reward:
            return jnp.where(goal_achieved, 10.0, -0.1), goal_achieved
        # get the palm to the hammer handle
        reward = -0.1 * jnp.linalg.norm(palm_pos - hamm_pos)
        # take hammer head to nail
        reward -= jnp.linalg.norm(head_pos - nail_pos)
        # make nail go inside
        reward -= 10 * jnp.linalg.norm(nail_pos - goal_pos)
        # velocity penalty
        reward -= 1e-2 * jnp.linalg.norm(data.qvel)
        # bonus for lifting up the hammer
        reward += jnp.where((hamm_pos[2] > 0.04) & (head_pos[2] > 0.04), 2.0, 0.0)
        # bonus for hammering the nail
        reward += jnp.where(goal_distance < 0.020, 25.0, 0.0)
        reward += jnp.where(goal_distance < 0.010, 75.0, 0.0)
        return reward, goal_achieved


class Pen(AdroitTask):
    """adroit_pen.py: turn the pen to the target's orientation. Success: the
    pen within 7.5 cm of its goal, its axis within cos 0.95 of the target's."""

    xml_file = "adroit_pen.xml"

    def __init__(self, reward_type: str = "dense", physics: str = "warp"):
        super().__init__(reward_type, physics)
        self.target_obj_body_id = self.object_id("body", "target")
        self.S_grasp_site_id = self.object_id("site", "S_grasp")
        self.obj_body_id = self.object_id("body", "Object")
        self.eps_ball_site_id = self.object_id("site", "eps_ball")
        self.obj_t_site_id = self.object_id("site", "object_top")
        self.obj_b_site_id = self.object_id("site", "object_bottom")
        self.tar_t_site_id = self.object_id("site", "target_top")
        self.tar_b_site_id = self.object_id("site", "target_bottom")

    def draw_model(self, key):
        desired_orien = jnp.stack(
            [
                self.uniform(derive_key(key, "target_x"), -1, 1),
                self.uniform(derive_key(key, "target_y"), -1, 1),
                jnp.zeros(()),
            ]
        )
        quat = euler2quat(desired_orien).astype(self.mjx_model.body_quat.dtype)
        body_quat = self.mjx_model.body_quat.at[self.target_obj_body_id].set(quat)
        return {"body_quat": body_quat}

    def model_from_state_dict(self, fields, state_dict):
        desired_orien = jnp.asarray(state_dict["desired_orien"])
        body_quat = fields["body_quat"].at[self.target_obj_body_id].set(desired_orien)
        return {"body_quat": body_quat}

    def episode_info(self, model, data):  # noqa: ARG002 (shared signature)
        # reset_model measures both lengths after set_state; the step divides
        # by them.
        sites = data.site_xpos
        return {
            "pen_length": jnp.linalg.norm(
                sites[self.obj_t_site_id] - sites[self.obj_b_site_id]
            ),
            "tar_length": jnp.linalg.norm(
                sites[self.tar_t_site_id] - sites[self.tar_b_site_id]
            ),
        }

    def orientations(self, data, info):
        sites = data.site_xpos
        obj_orien = (sites[self.obj_t_site_id] - sites[self.obj_b_site_id]) / info[
            "pen_length"
        ]
        desired_orien = (sites[self.tar_t_site_id] - sites[self.tar_b_site_id]) / info[
            "tar_length"
        ]
        return obj_orien, desired_orien

    def observe(self, data, info):
        obj_pos = data.xpos[self.obj_body_id]
        desired_pos = data.site_xpos[self.eps_ball_site_id]
        obj_orien, desired_orien = self.orientations(data, info)
        return jnp.concatenate(
            [
                data.qpos[:-6],
                obj_pos,
                data.qvel[-6:],
                obj_orien,
                desired_orien,
                obj_pos - desired_pos,
                obj_orien - desired_orien,
            ]
        )

    def outcome(self, data, info):
        obj_pos = data.xpos[self.obj_body_id]
        desired_loc = data.site_xpos[self.eps_ball_site_id]
        obj_orien, desired_orien = self.orientations(data, info)
        goal_distance = jnp.linalg.norm(obj_pos - desired_loc)
        orien_similarity = jnp.dot(obj_orien, desired_orien)
        goal_achieved = (goal_distance < 0.075) & (orien_similarity > 0.95)
        if self.sparse_reward:
            return jnp.where(goal_achieved, 10.0, -0.1), goal_achieved
        reward = -goal_distance + orien_similarity
        # bonus for being close to desired orientation
        close = goal_distance < 0.075
        reward += jnp.where(close & (orien_similarity > 0.9), 10.0, 0.0)
        reward += jnp.where(close & (orien_similarity > 0.95), 50.0, 0.0)
        # penalty for dropping the pen
        reward -= jnp.where(obj_pos[2] < 0.075, 5.0, 0.0)
        return reward, goal_achieved


class Relocate(AdroitTask):
    """adroit_relocate.py: carry the ball to the target. Success: the ball
    within 10 cm of the target."""

    xml_file = "adroit_relocate.xml"

    def __init__(self, reward_type: str = "dense", physics: str = "warp"):
        super().__init__(reward_type, physics)
        self.target_obj_site_id = self.object_id("site", "target")
        self.S_grasp_site_id = self.object_id("site", "S_grasp")
        self.obj_body_id = self.object_id("body", "Object")
        self.obj_translation_qpos_indices = jnp.array(
            [
                self.mj_model.jnt_qposadr[self.object_id("joint", name)]
                for name in ("OBJTx", "OBJTy", "OBJTz")
            ]
        )

    def draw_model(self, key):
        def draw(name, low, high):
            return self.uniform(derive_key(key, name), low, high)

        body_pos = self.mjx_model.body_pos.at[self.obj_body_id, :2].set(
            jnp.stack([draw("object_x", -0.15, 0.15), draw("object_y", -0.15, 0.3)])
        )
        target = jnp.stack(
            [
                draw("target_x", -0.2, 0.2),
                draw("target_y", -0.2, 0.2),
                draw("target_z", 0.15, 0.35),
            ]
        )
        site_pos = self.mjx_model.site_pos.at[self.target_obj_site_id].set(target)
        return {"body_pos": body_pos, "site_pos": site_pos}

    def model_from_state_dict(self, fields, state_dict):
        qp = jnp.asarray(state_dict["qpos"])
        obj_pos = jnp.asarray(state_dict["obj_pos"])
        body_pos = (
            fields["body_pos"]
            .at[self.obj_body_id]
            .set(obj_pos - qp[self.obj_translation_qpos_indices])
        )
        site_pos = (
            fields["site_pos"]
            .at[self.target_obj_site_id]
            .set(jnp.asarray(state_dict["target_pos"]))
        )
        return {"body_pos": body_pos, "site_pos": site_pos}

    def positions(self, data):
        return (
            data.xpos[self.obj_body_id],
            data.site_xpos[self.S_grasp_site_id],
            data.site_xpos[self.target_obj_site_id],
        )

    def observe(self, data, info):  # noqa: ARG002 (shared signature)
        obj_pos, palm_pos, target_pos = self.positions(data)
        return jnp.concatenate(
            [
                data.qpos[:-6],
                palm_pos - obj_pos,
                palm_pos - target_pos,
                obj_pos - target_pos,
            ]
        )

    def outcome(self, data, info):  # noqa: ARG002 (shared signature)
        obj_pos, palm_pos, target_pos = self.positions(data)
        goal_distance = jnp.linalg.norm(obj_pos - target_pos)
        goal_achieved = goal_distance < 0.1
        if self.sparse_reward:
            return jnp.where(goal_achieved, 10.0, -0.1), goal_achieved
        reward = -0.1 * jnp.linalg.norm(palm_pos - obj_pos)  # take hand to object
        lifted = obj_pos[2] > 0.04  # if object off the table
        # bonus for lifting the object, then hand and object to the target
        reward = jnp.where(lifted, reward + 1.0, reward)
        reward = jnp.where(
            lifted, reward - 0.5 * jnp.linalg.norm(palm_pos - target_pos), reward
        )
        reward = jnp.where(
            lifted, reward - 0.5 * jnp.linalg.norm(obj_pos - target_pos), reward
        )
        # bonus for object close to target
        reward += jnp.where(goal_distance < 0.1, 10.0, 0.0)
        # bonus for object "very" close to target
        reward += jnp.where(goal_distance < 0.05, 20.0, 0.0)
        return reward, goal_achieved


TASKS: dict[str, tuple[type[AdroitTask], str]] = {
    f"AdroitHand{name}{suffix}-v2": (task, reward_type)
    for name, task in (
        ("Door", Door),
        ("Hammer", Hammer),
        ("Pen", Pen),
        ("Relocate", Relocate),
    )
    for suffix, reward_type in (("", "dense"), ("Sparse", "sparse"))
}


def make(task_id: str, physics: str = "warp", **kwargs: Any) -> AdroitTask:
    """The task of a Gymnasium-Robotics id, such as "AdroitHandDoor-v2" or
    "AdroitHandPenSparse-v2"."""
    entry = TASKS.get(task_id)
    if entry is None:
        raise ValueError(f"No Adroit task {task_id!r}; known: {sorted(TASKS)}.")
    task, reward_type = entry
    return task(**{"reward_type": reward_type, **kwargs}, physics=physics)
