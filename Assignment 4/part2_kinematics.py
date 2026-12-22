"""Tutorial 4, Part 2 (E5-E8): 2D kinematics, Jacobian control, singularity."""
import numpy as np

L1, L2, LG = 0.45, 0.40, 0.12
SHOULDER_OFFSET = np.array([0.15, 0.45])  # relative to (x_base, 0)


def forward_kinematics(x_base, q):
    """E5: TCP pose [x, y, phi] from base position and joint angles (rad)."""
    q1, q2, q3 = q
    x = x_base + SHOULDER_OFFSET[0] + L1*np.cos(q1) + L2*np.cos(q1+q2) + LG*np.cos(q1+q2+q3)
    y = SHOULDER_OFFSET[1] + L1*np.sin(q1) + L2*np.sin(q1+q2) + LG*np.sin(q1+q2+q3)
    return np.array([x, y, q1+q2+q3])


def inverse_kinematics(shoulder, tcp, phi=0.0, elbow_up=True):
    """E6: IK with a given gripper orientation. Returns (None, d) if unreachable."""
    wrist = np.array([tcp[0] - LG*np.cos(phi), tcp[1] - LG*np.sin(phi)])
    dx, dy = wrist - np.asarray(shoulder)
    d = np.hypot(dx, dy)
    c2 = (d**2 - L1**2 - L2**2) / (2*L1*L2)
    if abs(c2) > 1:
        return None, d
    q2 = -np.arccos(c2) if elbow_up else np.arccos(c2)   # q2 < 0 = "elbow-up"
    q1 = np.arctan2(dy, dx) - np.arctan2(L2*np.sin(q2), L1 + L2*np.cos(q2))
    q3 = phi - q1 - q2
    return np.array([q1, q2, q3]), d


def jacobian(q):
    """E7: 3x3 analytical Jacobian d[x, y, phi]/d[q1, q2, q3]."""
    q1, q2, q3 = q
    s1, s12, s123 = np.sin(q1), np.sin(q1+q2), np.sin(q1+q2+q3)
    c1, c12, c123 = np.cos(q1), np.cos(q1+q2), np.cos(q1+q2+q3)
    return np.array([
        [-L1*s1 - L2*s12 - LG*s123, -L2*s12 - LG*s123, -LG*s123],
        [ L1*c1 + L2*c12 + LG*c123,  L2*c12 + LG*c123,  LG*c123],
        [1.0, 1.0, 1.0]])


if __name__ == "__main__":
    deg = np.degrees
    # ---- E6a: reachability with base at 0.30 m
    shoulder0 = np.array([0.30, 0.0]) + SHOULDER_OFFSET
    target = np.array([1.48, 0.82])
    q, d = inverse_kinematics(shoulder0, target)
    print(f"E6a: shoulder->wrist distance = {d:.3f} m, max reach = {L1+L2:.2f} m, "
          f"reachable = {q is not None}")

    # ---- E6b: base at 0.55 m
    shoulder1 = np.array([0.55, 0.0]) + SHOULDER_OFFSET
    q, d = inverse_kinematics(shoulder1, target)
    print(f"E6b: d = {d:.4f} m, q = {np.round(deg(q), 2)} deg")
    print("     FK check:", np.round(forward_kinematics(0.55, q), 4))

    # ---- E7: Jacobian and joint velocities
    J = jacobian(q)
    print("E7: J =\n", np.round(J, 4))
    print(f"     det J = {np.linalg.det(J):.4f}  (analytic L1*L2*sin q2 = {L1*L2*np.sin(q[1]):.4f})")
    qdot = np.linalg.solve(J, np.array([0.15, 0.0, 0.0]))
    print(f"     qdot = {np.round(qdot, 3)} rad/s = {np.round(deg(qdot), 1)} deg/s")

    # ---- E8: singularity and base compensation
    shoulder_s = np.array([0.30, 0.0]) + SHOULDER_OFFSET
    tcp8 = np.array([1.67, 0.45])
    dist = tcp8[0] - shoulder_s[0]
    print(f"E8a: horizontal shoulder->TCP = {dist:.2f} m, max reach = {L1+L2+LG:.2f} m")
    q_sing = np.zeros(3)
    print("     fully stretched TCP:", np.round(forward_kinematics(0.30, q_sing), 3),
          " det J =", np.linalg.det(jacobian(q_sing)))
    print("     J first row at singularity:", jacobian(q_sing)[0])

    q2 = np.radians(-45)
    d_w = np.sqrt(L1**2 + L2**2 + 2*L1*L2*np.cos(q2))     # shoulder->wrist distance
    wrist_x = tcp8[0] - LG
    xs_new = wrist_x - d_w
    x_base_new = xs_new - SHOULDER_OFFSET[0]
    dxb = x_base_new - 0.30
    dphi = dxb / 0.10
    print(f"E8c: d = {d_w:.4f} m, x_base_new = {x_base_new:.4f} m, dx_base = {dxb:.4f} m")
    print(f"     wheel rotation = {dphi:.3f} rad = {deg(dphi):.1f} deg")
    q1 = -np.arctan2(L2*np.sin(q2), L1 + L2*np.cos(q2))
    q3 = -q1 - q2
    print(f"     q = [{deg(q1):.1f}, -45.0, {deg(q3):.1f}] deg, "
          f"det J = {L1*L2*np.sin(q2):.3f}")