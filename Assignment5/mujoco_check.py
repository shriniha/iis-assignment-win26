#!/usr/bin/env python3
"""Run the pick-up in plain MuJoCo, without the semantic_digital_twin library.

The model is built from the same new_root.urdf and scene_config.py as sdt_program.py,
with the same servo laws. It needs only `mujoco` and `matplotlib`.
"""

import os
import re
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np

import scene_config as cfg
from pick_sequence import pick_up_milk
from rgbd import render_and_save_rgbd


def build_model():
    urdf = cfg.URDF_PATH.read_text()
    # keep visual geometry and fixed links; both are dropped by default for URDF
    urdf = re.sub(
        r"(<robot[^>]*>)",
        r'\1<mujoco><compiler discardvisual="false" fusestatic="false"/></mujoco>',
        urdf,
        count=1,
    )
    spec = mujoco.MjSpec.from_string(urdf)
    spec.option.timestep = cfg.STEP_SIZE
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = cfg.IMPRATIO
    for geom in spec.geoms:
        if geom.contype:
            geom.group = 3  # show visual geometry only

    base = spec.body("base_link")
    base.pos = cfg.robot_pos
    base.add_freejoint()

    world = spec.worldbody
    world.add_geom(
        name="yellow_floor", type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[3.25, 3.25, 0.005], pos=[0, 0, -0.005], rgba=[1, 1, 0, 1],
    )
    milk = world.add_body(name="milk_box", pos=cfg.milk_pos)
    milk.add_freejoint()
    milk.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX, size=np.array(cfg.MILK_SIZE) / 2, rgba=[1, 0, 0, 1]
    )
    cup = world.add_body(name="blue_cup", pos=cfg.cup_pos)
    cup.add_freejoint()
    cup.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[cfg.CUP_DIAMETER / 2, cfg.CUP_HEIGHT / 2, 0], rgba=[0, 0, 1, 1],
    )
    spec.body(cfg.CAMERA_LINK).add_camera(
        name=cfg.CAMERA_NAME, fovy=58.0, quat=cfg.OPTICAL_TO_MUJOCO_QUAT
    )

    for joint_name, gains in cfg.ACTUATOR_PARAMS.items():
        joint = spec.joint(joint_name)
        actuator = spec.add_actuator(
            name=cfg.actuator_name(joint_name),
            target=joint_name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            biastype=mujoco.mjtBias.mjBIAS_AFFINE,
            forcerange=[-gains["torque_limit"], gains["torque_limit"]],
        )
        if gains["kind"] == "velocity":
            actuator.gainprm[0] = gains["damping"]
            actuator.biasprm[2] = -gains["damping"]
        else:
            actuator.gainprm[0] = gains["stiffness"]
            actuator.biasprm[1] = -gains["stiffness"]
            actuator.biasprm[2] = -gains["damping"]
            actuator.ctrlrange = joint.range
    return spec.compile()


class PlainMujocoRobot:
    def __init__(self, model):
        self.model = model
        self.data = mujoco.MjData(model)

    def command(self, joint_name, value):
        self.data.actuator(cfg.actuator_name(joint_name)).ctrl[0] = value

    def position(self, body_name):
        return self.data.body(body_name).xpos.copy()

    def wait(self, seconds):
        for _ in range(round(seconds / self.model.opt.timestep)):
            mujoco.mj_step(self.model, self.data)

    def capture(self, phase):
        render_and_save_rgbd(
            self.model, self.data, cfg.CAMERA_NAME, str(cfg.IMAGE_DIR / phase)
        )


if __name__ == "__main__":
    Path(cfg.IMAGE_DIR).mkdir(exist_ok=True)
    robot = PlainMujocoRobot(build_model())
    robot.wait(1.0)
    for name, start in (("milk_box", cfg.milk_pos), ("blue_cup", cfg.cup_pos)):
        shift = np.linalg.norm(robot.position(name) - start) * 1000
        print(f"{name}: moved {shift:.2f} mm while settling on the counter")
    pick_up_milk(robot)
