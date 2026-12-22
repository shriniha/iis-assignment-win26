"""Scene, camera and actuator settings of Tutorial 5, shared by all programs."""

from pathlib import Path

HERE = Path(__file__).resolve().parent
XACRO_PATH = HERE / "Eva-Robot" / "root.xacro"
URDF_PATH = HERE / "Eva-Robot" / "new_root.urdf"
IMAGE_DIR = HERE / "images"

# --- Task 2: scene -----------------------------------------------------------
COUNTER_HEIGHT = 0.90  # top surface of counter_top, same value as in root.xacro
MILK_SIZE = (0.07, 0.07, 0.195)
CUP_DIAMETER = 0.08
CUP_HEIGHT = 0.10

# A body frame is in the middle of its shape, so half the height goes on top of
# the counter surface: the object neither floats nor clips.
milk_pos = (0.50, -0.15, COUNTER_HEIGHT + MILK_SIZE[2] / 2)
cup_pos = (0.50, 0.15, COUNTER_HEIGHT + CUP_HEIGHT / 2)

# The robot stands in front of the counter, in line with the milk. base_link is at
# the bottom of the base cylinder, one wheel radius (0.05 m) above the floor.
robot_pos = (-0.75, milk_pos[1], 0.05)

# --- Task 3: camera ----------------------------------------------------------
CAMERA_LINK = "camera_optical_frame"
CAMERA_NAME = f"{CAMERA_LINK}_rgbd"
# The optical frame looks along +Z with +Y down, a MuJoCo camera along -Z with +Y up.
# Half a turn about X maps one onto the other; quaternion order is (w, x, y, z).
OPTICAL_TO_MUJOCO_QUAT = [0.0, 1.0, 0.0, 0.0]

# --- Task 4: actuators, keyed by URDF joint name -------------------------------
ACTUATOR_PARAMS = {
    # wheels: commanded in rad/s
    "left_wheel_joint": {"kind": "velocity", "damping": 2.0, "torque_limit": 10.0},
    "right_wheel_joint": {"kind": "velocity", "damping": 2.0, "torque_limit": 10.0},
    # arm: commanded in m (lift) and rad
    "lift_joint": {
        "kind": "position",
        "stiffness": 20000.0,  # about 60 N of weight sags the lift by only 3 mm
        "damping": 1000.0,
        "torque_limit": 200.0,
    },
    "shoulder_joint": {
        "kind": "position",
        "stiffness": 400.0,
        "damping": 40.0,
        "torque_limit": 100.0,
    },
    "elbow_joint": {
        "kind": "position",
        "stiffness": 200.0,
        "damping": 20.0,
        "torque_limit": 100.0,
    },
    "wrist_roll_joint": {
        "kind": "position",
        "stiffness": 60.0,
        "damping": 6.0,
        "torque_limit": 20.0,
    },
    # fingers: 0 = closed, 0.06 = open. Closing on the 7 cm carton leaves a position
    # error of 3.5 cm, which the servo turns into a constant grip force of about 25 N.
    "finger_left_joint": {
        "kind": "position",
        "stiffness": 800.0,
        "damping": 20.0,
        "torque_limit": 25.0,
    },
    "finger_right_joint": {
        "kind": "position",
        "stiffness": 800.0,
        "damping": 20.0,
        "torque_limit": 25.0,
    },
    # kitchen
    "fridge_door_hinge_joint": {
        "kind": "position",
        "stiffness": 60.0,
        "damping": 8.0,
        "torque_limit": 30.0,
    },
}


def actuator_name(joint_name: str) -> str:
    kind = ACTUATOR_PARAMS[joint_name]["kind"]
    return f"{joint_name}_{'vel' if kind == 'velocity' else 'pos'}_servo"


# --- Physics options that keep a friction grasp from creeping ------------------
STEP_SIZE = 1e-3
IMPRATIO = 10.0
