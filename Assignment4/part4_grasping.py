"""Tutorial 4, Part 4 (E12-E15): grasp forces, object compliance, wrench transmission."""
import numpy as np
from part2_kinematics import inverse_kinematics, jacobian, SHOULDER_OFFSET

G = 9.81
MASS, W_M = 1.06, 0.08
K_OBJ, DD_MAX = 800.0, 0.030


def fn_min(mu, a_y):
    """E12/E14: minimum normal force per finger, from 2*mu*Fn >= m*(g + a_y)."""
    return MASS * (G + a_y) / (2.0 * mu)


def grip_window(fn_lo, fn_hi):
    """E13: closure-width window w_grip = w_m - 2*dd with dd = Fn / k_obj."""
    return W_M - 2*fn_lo/K_OBJ, W_M - 2*fn_hi/K_OBJ


if __name__ == "__main__":
    # E12
    lo = fn_min(0.35, 2.0)
    print(f"E12: m(g+a) = {MASS*(G+2.0):.2f} N, Fn_min = {lo:.2f} N per finger")

    # E13
    hi = K_OBJ * DD_MAX
    w_lo, w_hi = grip_window(lo, hi)
    print(f"E13: corridor = [{lo:.2f}, {hi:.2f}] N, margin = {hi/lo:.2f}")
    print(f"     dd at Fn_min = {1000*lo/K_OBJ:.1f} mm, window = [{1000*w_hi:.1f}, {1000*w_lo:.1f}] mm")

    # E14 (wet)
    wet = fn_min(0.18, 2.0)
    wet_static = fn_min(0.18, 0.0)
    print(f"E14: wet Fn_min = {wet:.2f} N (limit {hi:.0f} N) -> safe = {wet <= hi}")
    print(f"     dd = {1000*wet/K_OBJ:.1f} mm, w_grip = {1000*(W_M-2*wet/K_OBJ):.1f} mm")
    print(f"     static (a=0) Fn_min = {wet_static:.2f} N -> safe = {wet_static <= hi}")
    print(f"     friction capacity at limit = {2*0.18*hi:.2f} N vs weight {MASS*G:.2f} N")
    print(f"     mu needed at a=2: {MASS*(G+2)/(2*hi):.3f}")

    # E15: wrench transmission at the E6b configuration
    shoulder = np.array([0.55, 0.0]) + SHOULDER_OFFSET
    q, _ = inverse_kinematics(shoulder, np.array([1.48, 0.82]))
    J = jacobian(q)
    f_ext = np.array([0.0, -MASS*G, 0.0])
    d_tau = -J.T @ f_ext
    print("E15: J =\n", np.round(J, 3))
    print("     delta_tau = -J^T f_ext =", np.round(d_tau, 2), "N*m")