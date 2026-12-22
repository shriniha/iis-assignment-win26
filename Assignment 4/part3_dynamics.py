"""Tutorial 4, Part 3 (E9-E11): simplified planar dynamics M(q) qdd + g(q) = tau."""
import numpy as np

G = 9.81
M_BASE, M1, M2, MG = 25.0, 3.0, 2.0, 0.5
L1, L2, LG = 0.45, 0.40, 0.12
R_W = 0.10


def base_wheel_torque(x_dd):
    """E9: traction force and total wheel torque for base acceleration x_dd."""
    m_total = M_BASE + M1 + M2 + MG
    F = m_total * x_dd
    return m_total, F, F * R_W


def gravity_torques_point_mass():
    """E10: gravity torques at q = [0,0,0]; masses at distal link ends."""
    t1 = G * (M1*L1 + M2*(L1+L2) + MG*(L1+L2+LG))
    t2 = G * (M2*L2 + MG*(L2+LG))
    t3 = G * (MG*LG)
    return np.array([t1, t2, t3])


def elbow_torque(q2_dd):
    """E11: tau_2 = I22 * q2_dd + g_2 with diagonal inertia approximation."""
    I22 = M2*L2**2 + MG*(L2+LG)**2
    g2 = gravity_torques_point_mass()[1]
    return I22, I22*q2_dd, g2, I22*q2_dd + g2


if __name__ == "__main__":
    m, F, tau_w = base_wheel_torque(0.8)
    print(f"E9 : m_total = {m} kg, F = {F:.2f} N, tau_w = {tau_w:.2f} N*m")
    g = gravity_torques_point_mass()
    print("E10: g(q) =", np.round(g, 2), "N*m")
    I22, t_in, g2, t2 = elbow_torque(1.5)
    print(f"E11: I22 = {I22:.4f} kg*m^2, I22*qdd = {t_in:.3f}, g2 = {g2:.3f}, tau2 = {t2:.2f} N*m")