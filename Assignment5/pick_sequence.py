"""Tasks 5 and 6: approach, grasp and lift the milk, with one camera image per phase.

The sequence only sets actuator commands, exactly like the sliders in the MuJoCo GUI.
`robot` is any object with command(joint, value), position(body), wait(seconds) and
capture(phase).
"""

from scene_config import milk_pos, robot_pos

# lift command that brings the fingers to the middle of the carton
CARRIAGE_HEIGHT = 0.40  # height of the arm above the floor at lift_joint = 0
GRASP_LIFT = milk_pos[2] - CARRIAGE_HEIGHT
RAISED_LIFT = GRASP_LIFT + 0.15
FINGER_REACH = 0.80  # base centre to finger centre with the arm stretched forward
GOAL_X = milk_pos[0] - FINGER_REACH

WHEEL_RADIUS = 0.05
MAX_WHEEL_SPEED = 3.0  # rad/s, i.e. 0.15 m/s
RAMP_TIME = 0.05


def ramp(robot, joint, start, goal, seconds):
    steps = max(1, round(seconds / RAMP_TIME))
    for i in range(1, steps + 1):
        robot.command(joint, start + (goal - start) * i / steps)
        robot.wait(RAMP_TIME)


def drive_to(robot, goal_x, tolerance=0.004, timeout=30.0):
    """Drive straight along +X until the base is at goal_x."""
    elapsed = 0.0
    while elapsed < timeout:
        x, y, _ = robot.position("base_link")
        error = goal_x - x
        if abs(error) < tolerance:
            break
        speed = max(-MAX_WHEEL_SPEED, min(MAX_WHEEL_SPEED, 2.0 * error / WHEEL_RADIUS))
        for wheel in ("left_wheel_joint", "right_wheel_joint"):
            robot.command(wheel, speed)
        robot.wait(RAMP_TIME)
        elapsed += RAMP_TIME
    else:
        raise RuntimeError(f"Base did not reach x = {goal_x:.3f} m")
    for wheel in ("left_wheel_joint", "right_wheel_joint"):
        robot.command(wheel, 0.0)
    robot.wait(0.5)


def set_gripper(robot, opening):
    robot.command("finger_left_joint", opening)
    robot.command("finger_right_joint", opening)


def pick_up_milk(robot):
    """Run the whole sequence and return the measured rise of the carton in metres."""
    # Phase 1: approach. Open the gripper and raise the arm first, then drive.
    set_gripper(robot, 0.06)
    ramp(robot, "lift_joint", 0.0, GRASP_LIFT, 4.0)
    robot.wait(1.0)
    drive_to(robot, robot_pos[0] + 0.20)
    robot.capture("1_approach")
    drive_to(robot, GOAL_X)

    # Phase 2: grasp.
    start_z = robot.position("milk_box")[2]
    set_gripper(robot, 0.0)
    robot.wait(1.5)
    robot.capture("2_grasp")

    # Phase 3: lift.
    ramp(robot, "lift_joint", GRASP_LIFT, RAISED_LIFT, 2.0)
    robot.wait(1.0)
    robot.capture("3_lift")
    rise = robot.position("milk_box")[2] - start_z
    robot.wait(3.0)
    drop = start_z + rise - robot.position("milk_box")[2]
    print(f"Milk raised by {rise * 100:.1f} cm; it slipped {drop * 1000:.2f} mm in 3 s")
    if rise < 0.10 or drop > 0.005:
        raise RuntimeError("The milk was not held securely")
    return rise
