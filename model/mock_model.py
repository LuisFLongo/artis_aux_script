"""Write model.txt (format version 2, spherical3d) of an analytic 3D mock kilonova for ARTIS.

Everything here is an analytic prescription, not the output of a simulation:
  density   rho(v, theta, phi) ~ f(v) * g(theta, phi)
            f = 1 / (1 + (v/v0)^4) for v < vmax           (flat core, v^-4 envelope)
            g = (1 + 2 sin^2 theta) * (1 + 0.5 sin theta cos phi)
                (equatorial torus 3:1, plus a one-sided lobe along +x, so the model is truly 3D)
  Ye        Ye = 0.40 - 0.25 s,  s = sin^2 theta * (1 + 0.5 sin theta cos phi) / 1.5
            (0.40 at the poles, 0.15 in the equatorial lobe, ~0.32 on the opposite side of the equator)
  elements  L(Ye) = 1 / (1 + exp((Ye - 0.23) / 0.02))   lanthanide switch
            X_Fegroup    = 0.025                         (Fe + Ni; the only elements with atomic data here)
            X_lanthanide = 0.15 L                        (Ce, Nd)
            X_2ndpeak    = 0.30 + 0.10 L                 (Te, I, Xe, Ba)
            X_1stpeak    = 1 - the three above           (Sr, Zr)
            each group has fixed shares of radioactive and stable nuclides (GROUPS below)
"""

from pathlib import Path

import numpy as np

MSUN = 1.989e33
DAY = 86400.0
CLIGHT_KMS = 299792.458

t_model_days = 0.25
mass_total_msun = 0.03
vmax_c = 0.30
v0_c = 0.08
n_r, n_costheta, n_phi = 16, 12, 12

# shares of each group. A name without mass number is the column X_<element>_otherstable
GROUPS = {
    "fe": {"Fe": 0.8, "Ni": 0.2},
    "first": {"Sr89": 0.05, "Zr95": 0.05, "Zr97": 0.03, "Sr": 0.50, "Zr": 0.37},
    "second": {"Te132": 0.06, "I131": 0.05, "I133": 0.03, "Xe133": 0.05, "Ba140": 0.05, "Te": 0.30, "Xe": 0.26, "Ba": 0.20},
    "lan": {"Nd147": 0.10, "Ce141": 0.04, "Ce143": 0.03, "Ce": 0.38, "Nd": 0.45},
}
for shares in GROUPS.values():
    assert abs(sum(shares.values()) - 1.0) < 1e-12

vel_r_edges = np.linspace(0.0, vmax_c * CLIGHT_KMS, n_r + 1)
costheta_edges = np.linspace(-1.0, 1.0, n_costheta + 1)
phi_edges = np.linspace(0.0, 2.0 * np.pi, n_phi + 1)
phi_edges[-1] = 2.0 * np.pi

v_mid = 0.5 * (vel_r_edges[:-1] + vel_r_edges[1:])
mu_mid = 0.5 * (costheta_edges[:-1] + costheta_edges[1:])
phi_mid = 0.5 * (phi_edges[:-1] + phi_edges[1:])
# axes (phi, costheta, r), so that a flat index is i_r + n_r * (i_costheta + n_costheta * i_phi)
PHI, MU, V = np.meshgrid(phi_mid, mu_mid, v_mid, indexing="ij")
SINT = np.sqrt(1.0 - MU**2)

lobe = 1.0 + 0.5 * SINT * np.cos(PHI)
rho_shape = (1.0 / (1.0 + (V / (v0_c * CLIGHT_KMS)) ** 4)) * (1.0 + 2.0 * SINT**2) * lobe

r_edges_cm = vel_r_edges * 1e5 * t_model_days * DAY
dvol_r = (r_edges_cm[1:] ** 3 - r_edges_cm[:-1] ** 3) / 3.0
volume = dvol_r[None, None, :] * np.diff(costheta_edges)[None, :, None] * np.diff(phi_edges)[:, None, None]
rho = rho_shape * mass_total_msun * MSUN / np.sum(rho_shape * volume)

ye = 0.40 - 0.25 * SINT**2 * lobe / 1.5
lan_switch = 1.0 / (1.0 + np.exp((ye - 0.23) / 0.02))
x_group = {"fe": np.full_like(ye, 0.025), "lan": 0.15 * lan_switch, "second": 0.30 + 0.10 * lan_switch}
x_group["first"] = 1.0 - x_group["fe"] - x_group["lan"] - x_group["second"]

columns = {"X_Fegroup": x_group["fe"]}
for group, shares in GROUPS.items():
    for name, share in shares.items():
        colname = f"X_{name}" if any(ch.isdigit() for ch in name) else f"X_{name}_otherstable"
        columns[colname] = share * x_group[group]
columns["Ye"] = ye

ncells = rho.size
lines = [
    "format_version 2",
    "# analytic 3D mock kilonova (see make_model.py). rho [g/cm^3] at t_model_init_days; X_ columns are mass fractions",
    "coordinates spherical3d",
    f"cells_per_axis {n_r} {n_costheta} {n_phi}",
    f"t_model_init_days {t_model_days}",
    "vel_r_edges_kmps " + " ".join(repr(float(x)) for x in vel_r_edges),
    "costheta_edges " + " ".join(repr(float(x)) for x in costheta_edges),
    "phi_edges_radians " + " ".join(repr(float(x)) for x in phi_edges),
    f"cell_line_count {ncells}",
    "columns inputcellid rho " + " ".join(columns),
]
flat = {name: arr.ravel() for name, arr in columns.items()}
rho_flat = rho.ravel()
for cellid in range(ncells):
    lines.append(f"{cellid} {rho_flat[cellid]:.6e} " + " ".join(f"{flat[name][cellid]:.6e}" for name in columns))
Path("model.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

mass = rho * volume
print(f"cells {ncells}, total mass {mass.sum() / MSUN:.4f} Msun, rho {rho.min():.2e} to {rho.max():.2e} g/cm^3")
print(f"Ye {ye.min():.3f} to {ye.max():.3f}, mass-weighted mean {np.sum(ye * mass) / mass.sum():.3f}")
for group in x_group:
    print(f"  mass in group {group}: {np.sum(x_group[group] * mass) / MSUN:.5f} Msun")
