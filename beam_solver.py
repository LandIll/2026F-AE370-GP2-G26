"""
beam_solver.py
Core module for AE 370 Project 2 (Group 26 — Beechcraft Bonanza G36):
  1. Wing & flight-condition parameters (Tables 3 & 4).
  2. From-scratch 2nd-order finite-difference + Crank-Nicolson beam solver.
  3. Discrete 1-cosine gust (Eq. 8) and continuous Dryden turbulence (Eq. 9).
"""

import numpy as np
from scipy.linalg import eigh

# ======================================================================
# 1. Beechcraft Bonanza G36 Parameters (Tables 3 & 4)
# ======================================================================
b = 10.21                      # Wingspan [m]
S = 16.82                      # Wing area [m^2]
AR = b**2 / S                  # Aspect ratio [-]
c_bar = S / b                  # Mean geometric chord [m]
lam = 0.6                      # Taper ratio c_t / c_r [-]
c_r = 2 * S / (b * (1 + lam))  # Root chord [m]
c_t = lam * c_r                # Tip chord [m]
y_f = 0.6                      # Fuselage half-width [m]
ell = b / 2 - y_f              # Exposed semi-span length [m]
tau_r = 0.165                  # Root thickness ratio (NACA 23016.5)
tau_t = 0.12                   # Tip thickness ratio (NACA 23012)

E_al = 73.0e9                  # 2024-T3 Aluminum modulus [Pa]
rho_s = 12.2 + 201.0 / S       # Full-fuel planar density [kg/m^2]
m_r = rho_s * c_r              # Root mass per span [kg/m]
W = 1726.0 * 9.80665           # Max takeoff weight [N]
EI_r_max = E_al * 0.0394 * c_r * (tau_r * c_r) ** 3  # Solid-section upper bound [N*m^2]

U = 89.5                       # Cruise airspeed (174 KTAS) [m/s]
rho_a = 1.024                  # ISA air density at 6,000 ft [kg/m^3]
q = 0.5 * rho_a * U**2         # Dynamic pressure [Pa]
a0 = 2 * np.pi                 # TAT section lift slope [/rad]
e_span = 0.9                   # Span efficiency [-]
a = a0 / (1 + a0 / (np.pi * AR * e_span))  # Prandtl finite-wing lift slope, Eq. (5)
C_L = W / (q * S)              # Cruise lift coefficient [-]
alpha_0 = C_L / a              # Trim angle of attack [rad]

# MIL-F-8785C vertical Dryden turbulence parameters at h = 6,000 ft (Table 4)
L_W = 533.0  # Vertical length scale [m] (1750 ft)
SIGMA_W = {
    "light": 1.30,      # Exceedance 10^-2 [m/s]
    "moderate": 2.80,   # Exceedance 10^-3 [m/s]
    "severe": 6.00,     # Exceedance 10^-5 [m/s]
}


def get_wing_properties(N, f1_hz=6.5):
    """Return spanwise arrays (x, m, d, EI, f_s) on N intervals for assumed f1_hz [Hz]."""
    x = np.linspace(0.0, ell, N + 1)
    eta = 2.0 * (x + y_f) / b

    c = c_r - (c_r - c_t) * eta
    tau = tau_r - (tau_r - tau_t) * eta
    c_eff = 0.5 * (c + (4 * S / (np.pi * b)) * np.sqrt(np.maximum(0.0, 1.0 - eta**2)))

    m = rho_s * c                           # Mass per span [kg/m]
    d = 0.5 * rho_a * U * a * c_eff         # Plunge damping [N*s/m^2], Eq. (10)
    f_s = q * a * alpha_0 * c_eff           # Steady 1g lift [N/m], Eq. (5)
    ei_shape = (tau / tau_r) ** 3 * (c / c_r) ** 4  # EI(x)/EI_r, Eq. (3)

    # Back-calculate EI_r from assumed f1_hz via dimensionless 1st mode eigenvalue
    M_hat, _, K_hat, _ = build_matrices(1.0, N, m / m_r, np.zeros(N + 1), ei_shape)
    omega_hat_1 = np.sqrt(eigh(K_hat, M_hat, eigvals_only=True, subset_by_index=[0, 0])[0])
    EI_r = m_r * (ell**4) * (2.0 * np.pi * f1_hz / omega_hat_1) ** 2
    EI = EI_r * ei_shape

    return x, m, d, EI, f_s


# ======================================================================
# 2. Finite-Difference Matrices & Crank-Nicolson Time Marcher
# ======================================================================
def build_matrices(L, N, m, d, EI):
    """
    Build N x N finite-difference matrices M, C, K and nodal weights w_node
    for unknowns w_1..w_N (clamped root w_0 = 0, w_x(0) = 0; free tip M_N = V_N = 0).
    """
    dx = L / N

    # Curvature matrix D2 mapping [w_1..w_N] -> [(w_xx)_0..(w_xx)_{N-1}]
    D2 = np.zeros((N, N))
    D2[0, 0] = 2.0 / dx**2
    D2[1, 0], D2[1, 1] = -2.0 / dx**2, 1.0 / dx**2
    for i in range(2, N):
        D2[i, i - 2] = 1.0 / dx**2
        D2[i, i - 1] = -2.0 / dx**2
        D2[i, i] = 1.0 / dx**2

    # Trapezoidal weights (0.5 at x=0 for curvature, 0.5 at x=L for mass/damping/load)
    w_curv = np.ones(N) * dx
    w_curv[0] = 0.5 * dx
    w_node = np.ones(N) * dx
    w_node[-1] = 0.5 * dx

    K = D2.T @ np.diag(w_curv * EI[:-1]) @ D2
    M = np.diag(w_node * m[1:])
    C = np.diag(w_node * d[1:])
    return M, C, K, w_node


def solve_beam(L, N, m, d, EI, f_func, t_end, dt, w0=None, v0=None):
    """
    Time-march m*w_tt + d*w_t + (EI*w_xx)_xx = f(t, x) from 0 to t_end
    using Crank-Nicolson from scratch. Returns (t, x, w_hist, v_hist, E_hist).
    """
    x = np.linspace(0.0, L, N + 1)
    M, C, K, w_node = build_matrices(L, N, m, d, EI)

    n_steps = int(round(t_end / dt))
    dt = t_end / n_steps
    t = np.linspace(0.0, t_end, n_steps + 1)

    w_curr = np.zeros(N) if w0 is None else w0[1:].copy()
    v_curr = np.zeros(N) if v0 is None else v0[1:].copy()

    # Invert constant effective matrix K_eff once before the time loop
    K_eff = M + 0.5 * dt * C + 0.25 * dt**2 * K
    K_eff_inv = np.linalg.inv(K_eff)
    B = M + 0.5 * dt * C - 0.25 * dt**2 * K

    w_hist = np.zeros((n_steps + 1, N + 1))
    v_hist = np.zeros((n_steps + 1, N + 1))
    E_hist = np.zeros(n_steps + 1)

    w_hist[0, 1:] = w_curr
    v_hist[0, 1:] = v_curr
    E_hist[0] = 0.5 * (v_curr @ M @ v_curr + w_curr @ K @ w_curr)

    F_curr = w_node * f_func(0.0, x)[1:]

    for n in range(n_steps):
        F_next = w_node * f_func(t[n + 1], x)[1:]
        rhs = 0.25 * dt**2 * (F_next + F_curr) + B @ w_curr + dt * (M @ v_curr)

        w_next = K_eff_inv @ rhs
        v_next = (2.0 / dt) * (w_next - w_curr) - v_curr

        w_curr, v_curr, F_curr = w_next, v_next, F_next
        w_hist[n + 1, 1:] = w_curr
        v_hist[n + 1, 1:] = v_curr
        E_hist[n + 1] = 0.5 * (v_curr @ M @ v_curr + w_curr @ K @ w_curr)

    return t, x, w_hist, v_hist, E_hist


# ======================================================================
# 3. Gust & Continuous Turbulence Models (Eqs. 8 & 9)
# ======================================================================
def gust_1_cosine(t, U_ds, H, U_inf=U):
    """Discrete 1-cosine vertical gust velocity w_g(t) [m/s], Eq. (8)."""
    t_g = 2.0 * H / U_inf
    if 0.0 <= t <= t_g:
        return 0.5 * U_ds * (1.0 - np.cos(np.pi * U_inf * t / H))
    return 0.0


def generate_dryden_gust(t, sigma_w, L_w=L_W, U_inf=U, seed=42):
    """Continuous vertical Dryden turbulence w_g(t) [m/s], Eq. (9) (Trapezoidal rule)."""
    dt = t[1] - t[0]
    tau = L_w / U_inf
    K_gain = sigma_w * np.sqrt(tau / np.pi)

    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, np.sqrt(2.0 * np.pi / dt), size=len(t))

    A = np.array([[0.0, 1.0], [-1.0 / tau**2, -2.0 / tau]])
    B = np.array([0.0, 1.0 / tau**2])
    C = K_gain * np.array([1.0, np.sqrt(3.0) * tau])

    I = np.eye(2)
    A_d = np.linalg.solve(I - 0.5 * dt * A, I + 0.5 * dt * A)
    B_d = np.linalg.solve(I - 0.5 * dt * A, 0.5 * dt * B)

    state = np.zeros(2)
    wg = np.zeros(len(t))
    for n in range(len(t) - 1):
        state = A_d @ state + B_d * (noise[n] + noise[n + 1])
        wg[n + 1] = C @ state
    return wg