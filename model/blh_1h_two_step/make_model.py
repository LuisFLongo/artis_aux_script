"""Write an ARTIS model.txt (format version 2, spherical3d, mirror plane z=0) from the BLH tracers and WinNet.

Usage: make_model.py CACHE.npz [options]     (CACHE.npz comes from extract_winnet.py)

Method
  - Each tracer keeps its mass and its WinNet composition at the snapshot time (1 hour).
  - Its velocity is radial: the direction of its end position, with the speed of --velocity:
      radial      the radial velocity at the end of the trajectory (what WinNet's extrapolation used)
      asymptotic  c * sqrt(1 - 1/(h u_t)^2)
  - Tracers with h * u_t <= 1 (bound) are left out.
  - The simulation covers z > 0 only (x3 is the polar axis), so the model has mirror_plane z=0 and the cell
    density is the tracer mass of the half cell over the volume of the half cell.
  - Nuclides for which ARTIS has decay data get a column X_<nuclide>. All other nuclides of an element go
    into X_<element>_otherstable, which ARTIS never decays. Free neutrons are left out.
  - The column Ye is the mass-weighted hydrodynamic Ye of the tracers at the end of their trajectories.
  - q = QFRAC * qint, where qint is the adiabatically degraded heating before the snapshot (see extract_winnet.py).
"""

import argparse
from pathlib import Path

import numpy as np

MSUN = 1.98847e33
CLIGHT_KMS = 299792.458
ELSYMBOLS = (
    "n H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr "
    "Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir "
    "Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn"
).split()

p = argparse.ArgumentParser()
p.add_argument("cache")
p.add_argument("--artisdata", default="artis/data", help="data folder of the ARTIS clone")
p.add_argument("--velocity", choices=["radial", "asymptotic"], default="radial")
p.add_argument("--vmax", type=float, default=0.6, help="outer velocity of the grid in units of c")
p.add_argument("--nr", type=int, default=16)
p.add_argument("--ncostheta", type=int, default=6, help="cells in cos(theta) from 0 to 1 (half of the sphere)")
p.add_argument("--nphi", type=int, default=12)
p.add_argument("--qfrac", type=float, default=0.0, help="share of the WinNet heating before the snapshot in q")
p.add_argument("--minx", type=float, default=1e-20, help="a column needs this mass fraction in one cell or more")
p.add_argument("-o", "--outdir", default=".")
args = p.parse_args()

d = np.load(args.cache)
col = {name: d["scal"][:, i] for i, name in enumerate(d["columns"])}
Z, A, Y = d["Z"], d["A"], d["Y"].astype(np.float64)
mass = col["mass"]
t_snap = float(col["tsnap"][0])

pos = np.stack([col["x"], col["y"], col["z"]], axis=1)
vel = np.stack([col["vx"], col["vy"], col["vz"]], axis=1)
r = np.linalg.norm(pos, axis=1)
v_radial = np.einsum("ij,ij->i", pos, vel) / r / CLIGHT_KMS
bernoulli = col["h"] * col["ut"]
unbound = bernoulli > 1.0
v_asym = np.sqrt(np.clip(1.0 - 1.0 / np.maximum(bernoulli, 1.0) ** 2, 0.0, None))
speed = v_radial if args.velocity == "radial" else v_asym
mu = np.clip(pos[:, 2] / r, 0.0, 1.0)
phi = np.arctan2(pos[:, 1], pos[:, 0]) % (2.0 * np.pi)

nr, nt, nph = args.nr, args.ncostheta, args.nphi
vel_r_edges = np.linspace(0.0, args.vmax * CLIGHT_KMS, nr + 1)
costheta_edges = np.linspace(0.0, 1.0, nt + 1)
phi_edges = np.linspace(0.0, 2.0 * np.pi, nph + 1)
phi_edges[-1] = 2.0 * np.pi

i_r = np.floor(speed / args.vmax * nr).astype(int)
i_t = np.clip(np.floor(mu * nt).astype(int), 0, nt - 1)
i_p = np.clip(np.floor(phi / (2.0 * np.pi) * nph).astype(int), 0, nph - 1)
ingrid = unbound & (speed > 0.0) & (i_r < nr)
cellid = i_r + nr * (i_t + nt * i_p)
ncells = nr * nt * nph

r_edges_cm = vel_r_edges * 1e5 * t_snap
volume = (
    ((r_edges_cm[1:] ** 3 - r_edges_cm[:-1] ** 3) / 3.0)[None, None, :]
    * np.diff(costheta_edges)[None, :, None]
    * np.diff(phi_edges)[:, None, None]
).ravel()  # of the half cell with z > 0; flat index i_r + nr * (i_costheta + ncostheta * i_phi)

sel = np.flatnonzero(ingrid)
cellmass = np.bincount(cellid[sel], weights=mass[sel], minlength=ncells)  # Msun, half cell
ntracers = np.bincount(cellid[sel], minlength=ncells)
filled = cellmass > 0.0
rho = np.where(filled, cellmass * MSUN / volume, 0.0)

# mass-weighted abundances of each cell
Ycell = np.zeros((ncells, Y.shape[1]))
np.add.at(Ycell, cellid[sel], mass[sel, None] * Y[sel])
Ycell[filled] /= cellmass[filled, None]
Xcell = Ycell * A[None, :]
ye_snap = (Ycell * Z[None, :]).sum(axis=1)  # after the beta decays up to the snapshot
# the Ye column is the hydrodynamic Ye at the end of the trajectory, which the Ye-dependent grey opacity expects
ye_cell = np.bincount(cellid[sel], weights=mass[sel] * col["ye_end"][sel], minlength=ncells)
ye_cell[filled] /= cellmass[filled]
qcell = np.bincount(cellid[sel], weights=mass[sel] * col["qint"][sel], minlength=ncells)
qcell[filled] = np.clip(args.qfrac * qcell[filled] / cellmass[filled], 0.0, None)

# nuclides with decay data in ARTIS
decaying = {(28, 57), (28, 56), (27, 56), (24, 48), (23, 48), (27, 57), (26, 52), (25, 52), (21, 44)}
for fname in ("betaminusdecays.txt", "alphadecays.txt", "fissiondecays.txt"):
    for line in (Path(args.artisdata) / fname).read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            a_, z_ = line.split()[:2]
            decaying.add((int(z_), int(a_)))

columns = {}
other = {}
lumped = []
xmax = Xcell.max(axis=0)
for j in np.lexsort((A, Z)):
    z, a = int(Z[j]), int(A[j])
    if z == 0 or xmax[j] <= 0.0:
        continue
    if (z, a) in decaying and xmax[j] >= args.minx:
        columns[f"X_{ELSYMBOLS[z]}{a}"] = Xcell[:, j]
    else:
        other[z] = other.get(z, 0.0) + Xcell[:, j]
        lumped.append(j)
for z in sorted(other):
    if other[z].max() >= args.minx:
        columns[f"X_{ELSYMBOLS[z]}_otherstable"] = other[z]
fegroup = Xcell[:, (Z >= 21) & (Z <= 28)].sum(axis=1)
allcols = {"X_Fegroup": fegroup, **columns, "Ye": ye_cell}
if args.qfrac > 0.0:
    allcols["q"] = qcell

outdir = Path(args.outdir)
ids = np.flatnonzero(filled)
lines = [
    "format_version 2",
    f"# BLH tracers + WinNet at t = {t_snap:.6g} s (make_model.py: velocity={args.velocity}, qfrac={args.qfrac})",
    "# rho [g/cm^3] at t_model_init_days. The data cover z > 0, so the model is mirrored in the plane z = 0.",
    "coordinates spherical3d",
    "mirror_plane z=0",
    f"cells_per_axis {nr} {nt} {nph}",
    f"t_model_init_days {t_snap / 86400.0!r}",
    "vel_r_edges_kmps " + " ".join(repr(float(x)) for x in vel_r_edges),
    "costheta_edges " + " ".join(repr(float(x)) for x in costheta_edges),
    "phi_edges_radians " + " ".join(repr(float(x)) for x in phi_edges),
    f"cell_line_count {ids.size}",
    "columns inputcellid rho " + " ".join(allcols),
]
table = np.column_stack([arr[ids] for arr in allcols.values()])
for k, cid in enumerate(ids):
    lines.append(f"{cid} {rho[cid]:.6e} " + " ".join(f"{x:.6e}" for x in table[k]))
(outdir / "model.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

# summary
M = mass.sum()
ysum = d["Ysum_allsnap"]
Zall, Aall = d["Zall"], d["Aall"]
xglob = ysum * Aall[None, :] / M  # all tracers, each snapshot
key = {(int(z), int(a)): i for i, (z, a) in enumerate(zip(Zall, Aall, strict=True))}
rep = []
rep.append(f"snapshot time {t_snap:.6g} s = {t_snap / 86400:.5f} d; velocity = {args.velocity}; grid {nr} x {nt} x {nph}, vmax {args.vmax} c")
rep.append(f"tracers {mass.size}, mass {M:.6e} Msun (z > 0 only)")
rep.append(f"  bound (h u_t <= 1), left out:      {(~unbound).sum():6d} tracers, {mass[~unbound].sum():.4e} Msun ({mass[~unbound].sum() / M:.2%})")
outside = unbound & ~ingrid
rep.append(f"  unbound but outside the grid:      {outside.sum():6d} tracers, {mass[outside].sum():.4e} Msun ({mass[outside].sum() / M:.2%})")
rep.append(f"  in the model:                      {sel.size:6d} tracers, {mass[sel].sum():.4e} Msun in the half z > 0, {2 * mass[sel].sum():.4e} Msun with the mirror half")
rep.append(f"cells with matter {filled.sum()} of {ncells}; tracers per filled cell: median {int(np.median(ntracers[filled]))}, cells with fewer than 5: {int((ntracers[filled] < 5).sum())}")
rep.append(f"rho {rho[filled].min():.3e} to {rho[filled].max():.3e} g/cm^3; Ye {ye_cell[filled].min():.3f} to {ye_cell[filled].max():.3f}, mass-weighted {np.sum(ye_cell * cellmass) / cellmass.sum():.4f}")
rep.append(f"Ye of the composition at the snapshot (not written): {ye_snap[filled].min():.3f} to {ye_snap[filled].max():.3f}, mass-weighted {np.sum(ye_snap * cellmass) / cellmass.sum():.4f}")
rep.append(f"mean speed (mass-weighted) {np.sum(speed[sel] * mass[sel]) / mass[sel].sum():.4f} c; kinetic energy {np.sum(0.5 * mass[sel] * MSUN * (speed[sel] * CLIGHT_KMS * 1e5) ** 2) * 2:.3e} erg with the mirror half")
ncol_nuc = sum(1 for c in columns if not c.endswith("_otherstable"))
rep.append(f"columns: {ncol_nuc} nuclides with ARTIS decay data, {len(columns) - ncol_nuc} otherstable elements")
xm = (Xcell * cellmass[:, None]).sum(axis=0) / cellmass.sum()
rep.append(f"mass fraction of the model: neutrons {xm[Z == 0].sum():.3e}, nuclide columns {sum((columns[c] * cellmass).sum() for c in columns if not c.endswith('_otherstable')) / cellmass.sum():.4f}, otherstable {sum((columns[c] * cellmass).sum() for c in columns if c.endswith('_otherstable')) / cellmass.sum():.4f}")
lan = (Z >= 57) & (Z <= 71)
act = (Z >= 89) & (Z <= 103)
rep.append(f"lanthanide mass fraction {xm[lan].sum():.4e}, actinide {xm[act].sum():.4e}")
# lumped nuclides that WinNet still decays after the snapshot (all tracers; 1 yr against the snapshot)
isnap = int(np.argmin(np.abs(d["tsnap_all"] - t_snap)))
iyr = int(np.argmin(np.abs(d["tsnap_all"] - 3.1536e7)))
frozen = []
for j in lumped:
    i = key[(int(Z[j]), int(A[j]))]
    x0, x1 = xglob[isnap, i], xglob[iyr, i]
    if x0 > 0 and x1 < 0.5 * x0:
        frozen.append((x0, f"{ELSYMBOLS[int(Z[j])]}{int(A[j])}"))
frozen.sort(reverse=True)
rep.append(f"nuclides without ARTIS decay data that WinNet decays by more than half within 1 yr: {len(frozen)}, total mass fraction {sum(x for x, _ in frozen):.3e}")
rep.append("  largest: " + ", ".join(f"{n} {x:.1e}" for x, n in frozen[:15]))
if args.qfrac > 0:
    rep.append(f"q: {qcell[filled].min():.3e} to {qcell[filled].max():.3e} erg/g, mass-weighted {np.sum(qcell * cellmass) / cellmass.sum():.3e}")
(outdir / "model_summary.txt").write_text("\n".join(rep) + "\n", encoding="utf-8")
print("\n".join(rep))
np.savez(outdir / "model_cells.npz", cellmass_msun_half=cellmass, ntracers=ntracers, rho=rho, ye=ye_cell,
         vel_r_edges_kmps=vel_r_edges, costheta_edges=costheta_edges, phi_edges=phi_edges)
