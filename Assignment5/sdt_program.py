#!/usr/bin/env python3
"""Tutorial 5, Part 2: the kitchen and the robot as a semantic digital twin.

    python sdt_program.py             # MuJoCo GUI, drive the robot with the sliders
    python sdt_program.py --auto      # scripted approach, grasp and lift
    python sdt_program.py --auto --headless

In GUI mode, press Enter in the terminal to save an RGB-D image of the current phase.
"""

import argparse
import math
import os
import subprocess
import time

os.environ.setdefault("DISPLAY", ":1")
os.environ.setdefault("MUJOCO_GL", "glfw")

import mujoco
from semantic_digital_twin.adapters.multi_sim import (
    FixedConnection,
    HomogeneousTransformationMatrix,
    MujocoActuator,
    MujocoCamera,
    MujocoSim,
)
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.datastructures.camera_model import (
    CameraModality,
    CameraRange,
    CameraResolution,
    FieldOfView,
    FieldOfViewCameraModel,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.robot_parts import Camera
from semantic_digital_twin.world_description.connection_properties import (
    ServoGains,
    VelocityServoGains,
)
from semantic_digital_twin.world_description.connections import Connection6DoF
from semantic_digital_twin.world_description.geometry import Box, Color, Cylinder, Scale
from semantic_digital_twin.world_description.world_entity import (
    Body,
    PositionServo,
    VelocityServo,
)

try:
    from semantic_digital_twin.world_description.shape_collection import ShapeCollection
except ImportError:
    from semantic_digital_twin.world_description.world_entity import ShapeCollection

import scene_config as cfg
from pick_sequence import pick_up_milk
from rgbd import render_and_save_rgbd


# --- Task 1: xacro -> URDF ------------------------------------------------------
def convert_xacro():
    """Same as: xacro root.xacro -o new_root.urdf"""
    subprocess.run(
        ["xacro", cfg.XACRO_PATH.name, "-o", cfg.URDF_PATH.name],
        cwd=cfg.XACRO_PATH.parent,
        check=True,
    )


# --- Task 2: world --------------------------------------------------------------
def make_mobile(world):
    """Replace the fixed joint world -> base_link by a free 6-DoF connection."""
    base = world.get_body_by_name("base_link")
    fixed = world.get_connection(world.root, base)
    with world.modify_world():
        if fixed is not None:
            world.remove_connection(fixed)
        connection = Connection6DoF.create_with_dofs(
            parent=world.root, child=base, world=world
        )
        world.add_connection(connection)
    return connection


def add_object(world, name, shape):
    body = Body(
        name=PrefixedName(name=name, prefix="env"),
        visual=ShapeCollection([shape]),
        collision=ShapeCollection([shape]),
    )
    connection = Connection6DoF.create_with_dofs(
        parent=world.root, child=body, world=world
    )
    world.add_connection(connection)
    return connection


def place(world, connection, position):
    for dof, value in zip((connection.x, connection.y, connection.z), position):
        world.state[dof.id].position = value


def create_world():
    world = URDFParser(cfg.URDF_PATH.read_text()).create_world()
    c_robot = make_mobile(world)

    floor_shape = Box(
        scale=Scale(6.5, 6.5, 0.01), color=Color.from_rgba(1.0, 1.0, 0.0, 1.0)
    )
    milk_shape = Box(
        scale=Scale(*cfg.MILK_SIZE), color=Color.from_rgba(1.0, 0.0, 0.0, 1.0)
    )
    cup_shape = Cylinder(
        width=cfg.CUP_DIAMETER,
        height=cfg.CUP_HEIGHT,
        color=Color.from_rgba(0.0, 0.0, 1.0, 1.0),
    )
    with world.modify_world():
        floor = Body(
            name=PrefixedName(name="yellow_floor", prefix="env"),
            visual=ShapeCollection([floor_shape]),
            collision=ShapeCollection([floor_shape]),
        )
        # half the thickness down, so that the floor surface is exactly z = 0
        world.add_connection(
            FixedConnection(
                parent=world.root,
                child=floor,
                parent_T_connection_expression=HomogeneousTransformationMatrix.from_xyz_rpy(
                    z=-0.005
                ),
            )
        )
        c_milk = add_object(world, "milk_box", milk_shape)
        c_cup = add_object(world, "blue_cup", cup_shape)
        add_parametrized_actuators(world, cfg.ACTUATOR_PARAMS)
        attach_rgbd_camera_to_link(world)

    place(world, c_robot, cfg.robot_pos)
    place(world, c_milk, cfg.milk_pos)
    place(world, c_cup, cfg.cup_pos)
    return world


# --- Task 3: inspect the world and attach the camera ------------------------------
def inspect_world(world):
    names = [body.name.name for body in world.bodies]
    print("Camera frames:", [name for name in names if "camera" in name])
    print("Degrees of freedom:")
    for dof in world.degrees_of_freedom:
        servo = cfg.ACTUATOR_PARAMS.get(dof.name.name)
        if servo or "joint" in dof.name.name:
            print(f"  {dof.name.name:26s}", servo["kind"] if servo else "passive")


def attach_rgbd_camera_to_link(
    world,
    link_name=cfg.CAMERA_LINK,
    width=640,
    height=480,
    fovy=58.0,
    min_dist=0.1,
    max_dist=5.0,
):
    """Attach an RGB-D camera to the optical frame on the robot's mast."""
    link = world.get_body_by_name(link_name)
    prefix = world.name or "domestic_assistant"
    mj_camera = MujocoCamera(
        name=cfg.CAMERA_NAME,
        body=link,
        fovy=fovy,
        resolution=[float(width), float(height)],
        quaternion=list(cfg.OPTICAL_TO_MUJOCO_QUAT),
    )
    link.simulator_additional_properties.append(mj_camera)

    vertical = math.radians(fovy)
    horizontal = 2 * math.atan(math.tan(vertical / 2) * width / height)
    sensor = Camera(
        name=PrefixedName(name=f"{link_name}_rgbd_camera", prefix=prefix),
        root=link,
        camera_model=FieldOfViewCameraModel(
            angular_extent=FieldOfView(
                vertical_angle=vertical, horizontal_angle=horizontal
            ),
            image_resolution=CameraResolution(width=width, height=height),
        ),
        camera_range=CameraRange(minimum_distance=min_dist, maximum_distance=max_dist),
        modalities=(CameraModality.COLOR, CameraModality.DEPTH),
        simulator_additional_properties=[mj_camera],
    )
    if hasattr(world, "add_sensor"):
        world.add_sensor(sensor)
    return sensor


# --- Task 4: joints -> actuators ----------------------------------------------------
def add_parametrized_actuators(world, params):
    """Create one position or velocity servo per configured joint."""
    dof_by_name = {dof.name.name: dof for dof in world.degrees_of_freedom}
    missing = set(params) - set(dof_by_name)
    if missing:  # the original snippet skipped these without a word
        raise ValueError(f"Joints not in the URDF: {sorted(missing)}")

    prefix = world.name or "domestic_assistant"
    for joint_name, p in params.items():
        name = PrefixedName(name=cfg.actuator_name(joint_name), prefix=prefix)
        if p["kind"] == "velocity":
            servo = VelocityServo(
                name=name,
                gains=VelocityServoGains(
                    damping=p["damping"], torque_limit=p["torque_limit"]
                ),
            )
            servo.add_dof(dof_by_name[joint_name])
            mj_actuator = MujocoActuator.create_velocity_servo(servo)
        elif p["kind"] == "position":
            servo = PositionServo(
                name=name,
                gains=ServoGains(
                    stiffness=p["stiffness"],
                    damping=p["damping"],
                    torque_limit=p["torque_limit"],
                ),
            )
            servo.add_dof(dof_by_name[joint_name])
            mj_actuator = MujocoActuator.create_servo(servo)
        else:
            raise ValueError(f"Unsupported actuator kind: {p['kind']}")
        servo.simulator_additional_properties.append(mj_actuator)
        world.add_actuator(servo)


# --- Tasks 5 and 6: control and perception --------------------------------------------
class TwinRobot:
    """Access to the running simulation for pick_sequence.py."""

    def __init__(self, multi_sim):
        self.model = multi_sim.simulator._mj_model
        self.data = multi_sim.simulator._mj_data

    def command(self, joint_name, value):
        self.data.actuator(cfg.actuator_name(joint_name)).ctrl[0] = value

    def position(self, body_name):
        return self.data.body(body_name).xpos.copy()

    def wait(self, seconds):
        """Wait in simulated time; the physics runs in its own thread."""
        end = self.data.time + seconds
        while self.data.time < end:
            time.sleep(0.002)

    def capture(self, phase):
        render_and_save_rgbd(
            self.model, self.data, cfg.CAMERA_NAME, str(cfg.IMAGE_DIR / phase)
        )


def run_in_real_time(simulator):
    """Slow the physics thread down to the wall clock, so the sliders feel natural."""
    step = simulator.step_callback
    start_wall, start_sim = time.time(), simulator._mj_data.time

    def paced_step():
        step()
        ahead = (simulator._mj_data.time - start_sim) - (time.time() - start_wall)
        if ahead > 0.005:
            time.sleep(ahead)

    simulator.step_callback = paced_step


def aim_viewer(simulator):
    """Start the GUI with the robot and the counter in view."""
    viewer = getattr(simulator.renderer, "mj_viewer", simulator.renderer)
    with viewer.lock():
        viewer.cam.lookat[:] = [0.0, 0.0, 0.8]
        viewer.cam.distance = 3.8
        viewer.cam.azimuth = 35
        viewer.cam.elevation = -20
    viewer.sync()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--auto", action="store_true", help="run the pick-up script")
    parser.add_argument("--headless", action="store_true", help="no GUI window")
    args = parser.parse_args()
    cfg.IMAGE_DIR.mkdir(exist_ok=True)

    convert_xacro()
    world = create_world()
    inspect_world(world)

    multi_sim = MujocoSim(
        world=world,
        headless=args.headless,
        step_size=cfg.STEP_SIZE,
        integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
        cone=mujoco.mjtCone.mjCONE_ELLIPTIC,
        impratio=cfg.IMPRATIO,
    )
    multi_sim.start_simulation()
    robot = TwinRobot(multi_sim)
    try:
        if not args.headless:
            run_in_real_time(multi_sim.simulator)
            aim_viewer(multi_sim.simulator)
        robot.wait(1.0)
        if args.auto:
            pick_up_milk(robot)
        else:
            for phase in ("1_approach", "2_grasp", "3_lift"):
                input(f"Move the robot, then press Enter to save '{phase}' ... ")
                robot.capture(phase)
            input("Press Enter to quit ... ")
    except KeyboardInterrupt:
        pass
    finally:
        # Physics thread first: stop_simulation() alone stops the synchronizer while
        # the thread may still be using it.
        multi_sim.simulator.stop()
        multi_sim.synchronizer.stop()
        if not args.headless:
            time.sleep(1.0)  # let the GUI thread close its window before Python exits


if __name__ == "__main__":
    main()
