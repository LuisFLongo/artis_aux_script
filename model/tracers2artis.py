#!/usr/bin/env python3
"""Make an ARTIS model.txt from tracer trajectories and their WinNet post-processing.

Usage
  tracers2artis.py WINNETDIR [TRACERDIR] [-o OUTDIR] [options]

  WINNETDIR  run_NNNNN/WinNet_data.h5, and the link run_NNNNN/trajectory.dat that points to the tracer file
  TRACERDIR  folder with the tracer files, used if the links cannot be followed (see below)
             [the folder beside WINNETDIR that has the name of the link target's folder]
  OUTDIR     gets model.txt, model_summary.txt, model_cells.npz and the cache of step 1
             [./artis_<name of WINNETDIR>]

Tracer files
  tracer_NNNNNN.dat with the header "# dvol=...; rho0=...; mass=<Msun>" and the columns
  x3 x2 x1 [km]  time [s]  rho  press  rYE  rENT  rAbar  rFlag  Temperature  h  u_t
  1  The link trajectory.dat of each run is followed.
  2  If the link target does not exist (a link made on another machine), the target's name is read from the link
     and the file of that name is taken from the folder of the target's folder name next to WINNETDIR, e.g.
       .../BLH/X_WinNet2/run_00001/trajectory.dat -> /cluster/path/X/tracer_000016.dat   is read from   .../BLH/X/
     With TRACERDIR given, the fallback looks in TRACERDIR instead.

Two steps
  1  Read every tracer and its WinNet output into OUTDIR/cache_snap<i>.npz. This is slow (hours for 40,000
     tracers on a cold disk). If the cache is there it is used again; --redo reads everything anew.
  2  Bin the tracers on a spherical velocity grid and write model.txt (format version 2, spherical3d). Seconds.

Method
  - Each tracer keeps its mass and its WinNet composition at the snapshot (--tsnap, default the one nearest 1 h).
  - Its velocity is radial: the direction of its end position (x3 is the polar axis), with the speed of --velocity:
      radial      the radial velocity at the end of the trajectory
      asymptotic  c * sqrt(1 - 1/(h u_t)^2)
  - Tracers with h * u_t <= 1 (bound) are left out. Runs without a complete WinNet output are left out and
    listed in OUTDIR/cache_snap<i>.npz.bad.txt.
  - --mirror auto: if all tracers have z > 0, the model gets "mirror_plane z=0" and holds twice the tracer mass;
    otherwise the grid covers the full sphere. --ncostheta counts the cells of one hemisphere in both cases.
  - Nuclides for which ARTIS has decay data get a column X_<nuclide>. All other nuclides of an element go
    into X_<element>_otherstable, which ARTIS never decays. Free neutrons are left out.
  - The column Ye is the mass-weighted hydrodynamic Ye of the tracers at the end of their trajectories.
  - q = QFRAC * qint, with qint = (1/t_snap) * integral_0^t_snap engen_tot(t) t dt  [erg/g], the heating before the
    snapshot after adiabatic losses. The column is written only with --qfrac > 0.
"""

import argparse
import os
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

MSUN = 1.98847e33
CLIGHT_KMS = 299792.458
TGRID = np.logspace(1, 8, 141)  # s, common grid of the summed heating rate
ELSYMBOLS = (
    "n H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr "
    "Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir "
    "Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn"
).split()
trapezoid = getattr(np, "trapezoid", None) or np.trapz


# ---------------------------------------------------------------- step 1: tracers and WinNet -> cache

_CFG = {}


def _init(winnetdir, tracerdir, isnap, nsnap, nnuc):
    _CFG.update(winnetdir=winnetdir, tracerdir=tracerdir, isnap=isnap, nsnap=nsnap, nnuc=nnuc)


def lastnumber(name):
    return int(re.findall(r"\d+", name)[-1])


def find_tracer(winnetdir, rundir, tracerdir=None, how=False):
    """The tracer file of a run.

    1  Follow the link run_*/trajectory.dat.
    2  If its target does not exist, read the target's name and take the file of that name from the folder of the
       target's folder name beside WINNETDIR (or from TRACERDIR, if given).
    """
    link = os.path.join(winnetdir, rundir, "trajectory.dat")
    target = os.readlink(link) if os.path.islink(link) else link
    if not os.path.isabs(target):
        target = os.path.join(winnetdir, rundir, target)
    if os.path.isfile(target):
        return (target, "link followed") if how else target
    folder = tracerdir or os.path.join(os.path.dirname(os.path.abspath(winnetdir)),
                                       os.path.basename(os.path.dirname(target)))
    fallback = os.path.join(folder, os.path.basename(target))
    if os.path.isfile(fallback):
        return (fallback, "link target missing, file of the same name taken from this folder") if how else fallback
    raise FileNotFoundError(f"tracer of {rundir}: neither {target} nor {fallback}")


def read_tracer(path):
    with open(path, "rb") as f:
        head = f.readline().decode()
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 12000))
        tail = f.read().decode()
    header = dict(kv.split("=") for kv in head.strip().lstrip("# ").split("; "))
    rows = [r.split() for r in tail.split("\n")[1:] if r.strip() and not r.startswith("#")]
    rows = np.array([r for r in rows if len(r) == 13], float)
    a, b = rows[-1], rows[0]
    pos = a[[2, 1, 0]]  # x1 x2 x3
    vel = (a[[2, 1, 0]] - b[[2, 1, 0]]) / (a[3] - b[3])
    return float(header["mass"]), pos, vel, a[3], a[11], a[12], a[6]


def read_winnet(path):
    import h5py

    with h5py.File(path, "r") as f:
        return (f["snapshots/Y"][()], f["snapshots/time"][()], f["snapshots/Z"][()], f["snapshots/A"][()],
                f["energy/time"][()], f["energy/engen_tot"][()])


def work(rundirs):
    c = _CFG
    res, bad = [], []
    ysum = np.zeros((c["nsnap"], c["nnuc"]))
    heatsum = np.zeros(TGRID.size)
    for rundir in rundirs:
        try:
            tracerpath = find_tracer(c["winnetdir"], rundir, c["tracerdir"])
            tracerfile = os.path.basename(tracerpath)
            mass, pos, vel, tend, h, ut, ye_end = read_tracer(tracerpath)
            yall, tsnap, _, _, t, e = read_winnet(os.path.join(c["winnetdir"], rundir, "WinNet_data.h5"))
            if (yall.shape != (c["nsnap"], c["nnuc"]) or (t > 0).sum() < 10 or not np.isfinite(yall).all()
                    or not np.isfinite(e).all()):
                raise ValueError(f"incomplete WinNet output: snapshots {yall.shape}, energy points {t.size}")
            ts = tsnap[c["isnap"]]
            m = (t > 0) & (t < ts)
            tt = np.append(t[m], ts)
            ee = np.append(e[m], np.interp(ts, t, e))
            qint = trapezoid(ee * tt, tt) / ts
            tpos = t > 0
            heatsum += mass * np.interp(np.log(TGRID), np.log(t[tpos]), e[tpos])
            ysum += mass * yall
            res.append((lastnumber(tracerfile), lastnumber(rundir), mass, *pos, *vel, tend, h, ut, ye_end, qint, ts,
                        yall[c["isnap"]].astype(np.float32)))
        except Exception as exc:  # a run with a missing or an incomplete WinNet file, or a missing tracer
            bad.append((rundir, repr(exc)[:200]))
    return res, ysum, heatsum, bad


def find_reference(winnetdir, rundirs):
    """The snapshot times and the nuclide list of the first run with complete snapshots."""
    best = None
    for rundir in rundirs:
        try:
            yall, tsnap, z, a, _, _ = read_winnet(os.path.join(winnetdir, rundir, "WinNet_data.h5"))
        except Exception:
            continue
        if yall.ndim == 2 and yall.shape[0] == tsnap.size and (os.path.exists(os.path.join(winnetdir, rundir, "done"))
                                                                or best is not None):
            return tsnap, z, a
        if best is None and yall.ndim == 2:
            best = (tsnap[: yall.shape[0]], z, a)
    if best is None:
        sys.exit(f"no readable WinNet_data.h5 in {winnetdir}/run_*")
    return best


def extract(args, cache, tsnap_ref, zref, aref, isnap, rundirs):
    chunks = [rundirs[i : i + 100] for i in range(0, len(rundirs), 100)]
    scal, ys, bad = [], [], []
    ysum = np.zeros((tsnap_ref.size, zref.size))
    heatsum = np.zeros(TGRID.size)
    initargs = (args.winnetdir, args.tracerdir, isnap, tsnap_ref.size, zref.size)
    with Pool(args.nproc, initializer=_init, initargs=initargs) as pool:
        for i, (res, ysum_c, heat_c, bad_c) in enumerate(pool.imap_unordered(work, chunks)):
            bad += bad_c
            scal += [r[:-1] for r in res]
            ys += [r[-1] for r in res]
            ysum += ysum_c
            heatsum += heat_c
            if i % 20 == 0 or i + 1 == len(chunks):
                print(f"  {i + 1}/{len(chunks)} chunks, {len(scal)} tracers read, {len(bad)} bad", flush=True)
    if not scal:
        sys.exit("no tracer could be read; first errors: " + "; ".join(f"{r}: {m}" for r, m in sorted(bad)[:3]))
    scal, ys = np.array(scal), np.stack(ys)
    order = np.argsort(scal[:, 0])
    scal, ys = scal[order], ys[order]
    keep = ys.max(axis=0) > 0
    np.savez_compressed(
        cache,
        columns="tracerid run mass x y z vx vy vz tend h ut ye_end qint tsnap".split(),
        scal=scal, Y=ys[:, keep], Z=zref[keep], A=aref[keep],
        Zall=zref, Aall=aref, Ysum_allsnap=ysum, tsnap_all=tsnap_ref, tgrid=TGRID, heatsum=heatsum,
    )
    Path(str(cache) + ".bad.txt").write_text("".join(f"{r} {msg}\n" for r, msg in sorted(bad)), encoding="utf-8")
    print(f"step 1 done: {scal.shape[0]} tracers, {int(keep.sum())} nuclides, {len(bad)} unusable runs -> {cache}")


# ---------------------------------------------------------------- step 2: cache -> model.txt


def make_model(args, cache, nrundirs):
    d = np.load(cache)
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
    mu = pos[:, 2] / r
    phi = np.arctan2(pos[:, 1], pos[:, 0]) % (2.0 * np.pi)

    onesided = bool((mu >= 0).all() or (mu <= 0).all())
    mirror = onesided if args.mirror == "auto" else args.mirror == "yes"
    if mirror:
        if not onesided:
            print(f"WARNING: --mirror yes, but the tracers are on both sides of z = 0 "
                  f"({mass[mu < 0].sum() / mass.sum():.1%} of the mass at z < 0); the two sides are averaged")
        mu = np.abs(mu)
    mfac = 2.0 if mirror and onesided else 1.0  # model mass over tracer mass
    dens_fac = 0.5 if mirror and not onesided else 1.0  # both sides folded into the half cell

    nr, nph = args.nr, args.nphi
    nt = args.ncostheta if mirror else 2 * args.ncostheta
    mu_lo = 0.0 if mirror else -1.0
    vel_r_edges = np.linspace(0.0, args.vmax * CLIGHT_KMS, nr + 1)
    costheta_edges = np.linspace(mu_lo, 1.0, nt + 1)
    costheta_edges[0], costheta_edges[-1] = mu_lo, 1.0
    phi_edges = np.linspace(0.0, 2.0 * np.pi, nph + 1)
    phi_edges[-1] = 2.0 * np.pi

    i_r = np.floor(speed / args.vmax * nr).astype(int)
    i_t = np.clip(np.floor((mu - mu_lo) / (1.0 - mu_lo) * nt).astype(int), 0, nt - 1)
    i_p = np.clip(np.floor(phi / (2.0 * np.pi) * nph).astype(int), 0, nph - 1)
    ingrid = unbound & (speed > 0.0) & (i_r < nr)
    cellid = i_r + nr * (i_t + nt * i_p)
    ncells = nr * nt * nph

    r_edges_cm = vel_r_edges * 1e5 * t_snap
    volume = (
        ((r_edges_cm[1:] ** 3 - r_edges_cm[:-1] ** 3) / 3.0)[None, None, :]
        * np.diff(costheta_edges)[None, :, None]
        * np.diff(phi_edges)[:, None, None]
    ).ravel()  # of the cell in the file (with a mirror plane: its half with z > 0)

    sel = np.flatnonzero(ingrid)
    if sel.size == 0:
        sys.exit("no unbound tracer inside the velocity grid")
    cellmass = np.bincount(cellid[sel], weights=mass[sel], minlength=ncells)  # Msun of tracers in the cell
    ntracers = np.bincount(cellid[sel], minlength=ncells)
    filled = cellmass > 0.0
    rho = np.where(filled, dens_fac * cellmass * MSUN / volume, 0.0)

    Ycell = np.zeros((ncells, Y.shape[1]))
    np.add.at(Ycell, cellid[sel], mass[sel, None] * Y[sel])
    Ycell[filled] /= cellmass[filled, None]
    Xcell = Ycell * A[None, :]
    ye_snap = (Ycell * Z[None, :]).sum(axis=1)  # after the beta decays up to the snapshot
    ye_cell = np.bincount(cellid[sel], weights=mass[sel] * col["ye_end"][sel], minlength=ncells)
    ye_cell[filled] /= cellmass[filled]
    qcell = np.bincount(cellid[sel], weights=mass[sel] * col["qint"][sel], minlength=ncells)
    qcell[filled] = np.clip(args.qfrac * qcell[filled] / cellmass[filled], 0.0, None)

    # nuclides with decay data in ARTIS
    decaying = {(28, 57), (28, 56), (27, 56), (24, 48), (23, 48), (27, 57), (26, 52), (25, 52), (21, 44)}
    for fname in ("betaminusdecays.txt", "alphadecays.txt", "fissiondecays.txt"):
        fpath = Path(args.artisdata) / fname
        if not fpath.is_file():
            sys.exit(f"{fpath} not found: give the data folder of the ARTIS clone with --artisdata")
        for line in fpath.read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                a_, z_ = line.split()[:2]
                decaying.add((int(z_), int(a_)))

    columns, other, lumped = {}, {}, []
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
    name = args.name or Path(os.path.abspath(args.winnetdir)).name
    lines = [
        "format_version 2",
        f"# {name}: tracers + WinNet at t = {t_snap:.6g} s (tracers2artis.py: velocity={args.velocity}, qfrac={args.qfrac})",
        "# rho [g/cm^3] at t_model_init_days."
        + (" The model is mirrored in the plane z = 0." if mirror else " The grid covers the full sphere."),
        "coordinates spherical3d",
        *(["mirror_plane z=0"] if mirror else []),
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
    msel = mass[sel].sum()
    side = "one side of z = 0 only" if onesided else "both sides of z = 0"
    rep = [
        f"WinNet  {os.path.abspath(args.winnetdir)}",
        f"tracers {args.tracersfound}",
        f"snapshot time {t_snap:.6g} s = {t_snap / 86400:.5f} d; velocity = {args.velocity}; grid {nr} x {nt} x {nph}, "
        f"vmax {args.vmax} c; mirror plane z=0: {'yes' if mirror else 'no'}",
        f"WinNet runs {nrundirs}; usable {mass.size}, mass {M:.6e} Msun ({side})",
        f"  bound (h u_t <= 1), left out:      {(~unbound).sum():6d} tracers, {mass[~unbound].sum():.4e} Msun ({mass[~unbound].sum() / M:.2%})",
    ]
    outside = unbound & ~ingrid
    rep.append(f"  unbound but outside the grid:      {outside.sum():6d} tracers, {mass[outside].sum():.4e} Msun ({mass[outside].sum() / M:.2%})")
    rep.append(f"  in the model:                      {sel.size:6d} tracers, {msel:.4e} Msun"
               + (f"; {mfac * msel:.4e} Msun with the mirror half" if mfac > 1 else ""))
    rep.append(f"model mass {mfac * msel:.6e} Msun")
    rep.append(f"cells with matter {filled.sum()} of {ncells}; tracers per filled cell: median {int(np.median(ntracers[filled]))}, cells with fewer than 5: {int((ntracers[filled] < 5).sum())}")
    rep.append(f"rho {rho[filled].min():.3e} to {rho[filled].max():.3e} g/cm^3; Ye {ye_cell[filled].min():.3f} to {ye_cell[filled].max():.3f}, mass-weighted {np.sum(ye_cell * cellmass) / cellmass.sum():.4f}")
    rep.append(f"Ye of the composition at the snapshot (not written): {ye_snap[filled].min():.3f} to {ye_snap[filled].max():.3f}, mass-weighted {np.sum(ye_snap * cellmass) / cellmass.sum():.4f}")
    ekin = mfac * np.sum(0.5 * mass[sel] * MSUN * (speed[sel] * CLIGHT_KMS * 1e5) ** 2)
    rep.append(f"mean speed (mass-weighted) {np.sum(speed[sel] * mass[sel]) / msel:.4f} c; kinetic energy of the model {ekin:.3e} erg")
    ncol_nuc = sum(1 for c in columns if not c.endswith("_otherstable"))
    rep.append(f"columns: {ncol_nuc} nuclides with ARTIS decay data, {len(columns) - ncol_nuc} otherstable elements")
    xm = (Xcell * cellmass[:, None]).sum(axis=0) / cellmass.sum()
    xnuc = sum((columns[c] * cellmass).sum() for c in columns if not c.endswith("_otherstable")) / cellmass.sum()
    xoth = sum((columns[c] * cellmass).sum() for c in columns if c.endswith("_otherstable")) / cellmass.sum()
    rep.append(f"mass fraction of the model: neutrons {xm[Z == 0].sum():.3e}, nuclide columns {xnuc:.4f}, otherstable {xoth:.4f}")
    lan = (Z >= 57) & (Z <= 71)
    act = (Z >= 89) & (Z <= 103)
    rep.append(f"lanthanide mass fraction {xm[lan].sum():.4e}, actinide {xm[act].sum():.4e}")
    # lumped nuclides that WinNet still decays after the snapshot (all tracers; a later snapshot against this one)
    tall = d["tsnap_all"]
    isnap = int(np.argmin(np.abs(tall - t_snap)))
    later = np.flatnonzero(tall > t_snap * 1.0001)
    if later.size:
        ilater = int(later[np.argmin(np.abs(np.log(tall[later] / 3.1536e7)))])
        xglob = d["Ysum_allsnap"] * d["Aall"][None, :] / M
        key = {(int(z), int(a)): i for i, (z, a) in enumerate(zip(d["Zall"], d["Aall"]))}
        frozen = []
        for j in lumped:
            i = key[(int(Z[j]), int(A[j]))]
            x0, x1 = xglob[isnap, i], xglob[ilater, i]
            if x0 > 0 and x1 < 0.5 * x0:
                frozen.append((x0, f"{ELSYMBOLS[int(Z[j])]}{int(A[j])}"))
        frozen.sort(reverse=True)
        rep.append(f"nuclides without ARTIS decay data that WinNet decays by more than half until t = {tall[ilater]:.4g} s: "
                   f"{len(frozen)}, total mass fraction {sum(x for x, _ in frozen):.3e}")
        rep.append("  largest: " + ", ".join(f"{n} {x:.1e}" for x, n in frozen[:15]))
    if args.qfrac > 0:
        rep.append(f"q: {qcell[filled].min():.3e} to {qcell[filled].max():.3e} erg/g, mass-weighted {np.sum(qcell * cellmass) / cellmass.sum():.3e}")
    (outdir / "model_summary.txt").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))
    np.savez(outdir / "model_cells.npz", cellmass_msun_tracers=cellmass, ntracers=ntracers, rho=rho, ye=ye_cell,
             vel_r_edges_kmps=vel_r_edges, costheta_edges=costheta_edges, phi_edges=phi_edges, mirror=mirror)
    print(f"step 2 done: {outdir / 'model.txt'}")


# ---------------------------------------------------------------- main


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("winnetdir", help="folder with run_*/WinNet_data.h5 and the links run_*/trajectory.dat")
    p.add_argument("-o", "--outdir", default=None, help="[./artis_<name of WINNETDIR>]")
    p.add_argument("tracerdir", nargs="?", default=None,
                   help="folder with the tracer files for the fallback [folder beside WINNETDIR named by the links]")
    p.add_argument("--tsnap", type=float, default=3600.0, help="snapshot time in s; the nearest WinNet snapshot is taken [3600]")
    p.add_argument("--velocity", choices=["radial", "asymptotic"], default="radial")
    p.add_argument("--vmax", type=float, default=0.6, help="outer velocity of the grid in units of c [0.6]")
    p.add_argument("--nr", type=int, default=16, help="radial cells [16]")
    p.add_argument("--ncostheta", type=int, default=6, help="polar cells of one hemisphere [6]")
    p.add_argument("--nphi", type=int, default=12, help="azimuthal cells [12]")
    p.add_argument("--mirror", choices=["auto", "yes", "no"], default="auto", help="mirror plane z=0 [auto]")
    p.add_argument("--qfrac", type=float, default=0.0, help="share of the WinNet heating before the snapshot in q [0]")
    p.add_argument("--minx", type=float, default=1e-20, help="a column needs this mass fraction in one cell or more")
    p.add_argument("--artisdata", default=os.environ.get("ARTIS_DATA", "artis/data"),
                   help="data folder of the ARTIS clone [$ARTIS_DATA, or artis/data]")
    p.add_argument("--name", default=None, help="name for the comment line of model.txt [name of WINNETDIR]")
    p.add_argument("--nproc", type=int, default=min(16, os.cpu_count() or 1), help="processes of step 1")
    p.add_argument("--limit", type=int, default=0, help="read only the first N runs (for a test)")
    p.add_argument("--redo", action="store_true", help="read tracers and WinNet anew even if the cache is there")
    args = p.parse_args()

    for folder in filter(None, (args.winnetdir, args.tracerdir)):
        if not os.path.isdir(folder):
            sys.exit(f"not a folder: {folder}")
    args.winnetdir = os.path.abspath(args.winnetdir)
    if args.outdir is None:
        args.outdir = "artis_" + os.path.basename(args.winnetdir)
    rundirs = sorted(x for x in os.listdir(args.winnetdir) if x.startswith("run_"))
    if not rundirs:
        sys.exit(f"no run_* folders in {args.winnetdir}")
    if args.limit:
        rundirs = rundirs[: args.limit]
    os.makedirs(args.outdir, exist_ok=True)
    args.tracersfound = "not found"
    for rundir in rundirs[:50]:
        try:
            path, how = find_tracer(args.winnetdir, rundir, args.tracerdir, how=True)
            args.tracersfound = f"{os.path.dirname(path)} ({how})"
            break
        except OSError:
            continue
    print(f"tracer files: {args.tracersfound}")

    tsnap_ref, zref, aref = find_reference(args.winnetdir, rundirs)
    isnap = int(np.argmin(np.abs(np.log(tsnap_ref / args.tsnap))))
    print(f"WinNet snapshots [s]: {' '.join(f'{t:.4g}' for t in tsnap_ref)}  ->  using {tsnap_ref[isnap]:.6g} s")
    cache = Path(args.outdir) / (f"cache_snap{isnap}" + (f"_first{args.limit}" if args.limit else "") + ".npz")
    if cache.is_file() and not args.redo:
        print(f"step 1 skipped: using {cache} (--redo reads everything anew)")
    else:
        print(f"step 1: reading {len(rundirs)} runs with {args.nproc} processes")
        extract(args, cache, tsnap_ref, zref, aref, isnap, rundirs)
    make_model(args, cache, len(rundirs))


if __name__ == "__main__":
    main()
