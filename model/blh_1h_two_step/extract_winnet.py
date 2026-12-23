"""Read the tracer end states and the WinNet results of the BLH run into one cache file.

Usage: extract_winnet.py TRACERDIR WINNETDIR CACHE.npz [snapshot_index]

TRACERDIR  tracer_NNNNNN.dat files (columns x3 x2 x1 time rho press rYE rENT rAbar rFlag Temperature h u_t)
WINNETDIR  run_NNNNN/WinNet_data.h5; the link run_NNNNN/trajectory.dat names the tracer file
The cache holds, for each tracer: mass [Msun], end position [km], end velocity [km/s], h, u_t, the abundances
Y of the chosen WinNet snapshot (default 0, i.e. 1 hour), and the time-weighted heating integral
  qint = (1 / t_snap) * integral_0^t_snap engen_tot(t) * t dt   [erg/g]
which is the energy that radiation-dominated matter still holds at t_snap after adiabatic losses, before any
correction for neutrinos. It also holds mass-weighted sums over all tracers: Y of all eight snapshots, and
engen_tot on a common time grid.
"""

import os
import sys
from multiprocessing import Pool

import h5py
import numpy as np

TRACERDIR, WINNETDIR, CACHE = sys.argv[1:4]
ISNAP = int(sys.argv[4]) if len(sys.argv) > 4 else 0
TGRID = np.logspace(1, 8, 141)  # s, common grid of the heating rate


def read_tracer(tracerfile):
    with open(os.path.join(TRACERDIR, tracerfile), "rb") as f:
        head = f.read(400).decode()
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 12000))
        tail = f.read().decode()
    header = dict(kv.split("=") for kv in head.split("\n")[0].lstrip("# ").split("; "))
    rows = [r.split() for r in tail.split("\n")[1:] if r.strip() and not r.startswith("#")]
    rows = np.array([r for r in rows if len(r) == 13], float)
    a, b = rows[-1], rows[0]
    pos = a[[2, 1, 0]]  # x1 x2 x3
    vel = (a[[2, 1, 0]] - b[[2, 1, 0]]) / (a[3] - b[3])
    return float(header["mass"]), pos, vel, a[3], a[11], a[12], a[6]


def work(rundirs):
    res = []
    ysum = None
    heatsum = np.zeros(TGRID.size)
    bad = []
    za = tsnap = None
    for rundir in rundirs:
      try:
          tracerfile = os.path.basename(os.readlink(os.path.join(WINNETDIR, rundir, "trajectory.dat")))
          mass, pos, vel, tend, h, ut, ye_end = read_tracer(tracerfile)
          with h5py.File(os.path.join(WINNETDIR, rundir, "WinNet_data.h5"), "r") as f:
              yall = f["snapshots/Y"][()]
              tsnap = f["snapshots/time"][()]
              za = (f["snapshots/Z"][()], f["snapshots/A"][()])
              t = f["energy/time"][()]
              e = f["energy/engen_tot"][()]
          if yall.shape[0] != 8 or (t > 0).sum() < 10 or not np.isfinite(yall).all() or not np.isfinite(e).all():
              raise ValueError(f"incomplete WinNet output: snapshots {yall.shape}, energy points {t.size}")
          ts = tsnap[ISNAP]
          e_ts = np.interp(ts, t, e)
          m = (t > 0) & (t < ts)
          tt = np.append(t[m], ts)
          ee = np.append(e[m], e_ts)
          qint = np.trapezoid(ee * tt, tt) / ts
          pos_t = t > 0
          heat = np.interp(np.log(TGRID), np.log(t[pos_t]), e[pos_t])
          ysum = mass * yall if ysum is None else ysum + mass * yall
          heatsum += mass * heat
          res.append((int(tracerfile[7:13]), int(rundir[4:]), mass, *pos, *vel, tend, h, ut, ye_end, qint, ts,
                      yall[ISNAP].astype(np.float32)))
      except Exception as exc:  # a run with a missing or an incomplete WinNet file
        bad.append((rundir, repr(exc)[:200]))
    return res, ysum, heatsum, za, tsnap, bad


if __name__ == "__main__":
    rundirs = sorted(d for d in os.listdir(WINNETDIR) if d.startswith("run_"))
    chunks = [rundirs[i : i + 100] for i in range(0, len(rundirs), 100)]
    scal, ys, bad = [], [], []
    za = tsnap = None
    ysum = None
    heatsum = 0.0
    with Pool(16) as pool:
        for i, (res, ysum_c, heat_c, za_c, tsnap_c, bad_c) in enumerate(pool.imap_unordered(work, chunks)):
            bad += bad_c
            if za_c is not None:
                za, tsnap = za_c, tsnap_c
            if ysum_c is None:
                continue
            for r in res:
                scal.append(r[:-1])
                ys.append(r[-1])
            ysum = ysum_c if ysum is None else ysum + ysum_c
            heatsum = heatsum + heat_c
            if i % 20 == 0:
                print(f"{i + 1}/{len(chunks)} chunks", flush=True)
    scal = np.array(scal)
    ys = np.stack(ys)
    order = np.argsort(scal[:, 0])
    scal, ys = scal[order], ys[order]
    keep = ys.max(axis=0) > 0
    np.savez_compressed(
        CACHE,
        columns="tracerid run mass x y z vx vy vz tend h ut ye_end qint tsnap".split(),
        scal=scal, Y=ys[:, keep], Z=za[0][keep], A=za[1][keep],
        Zall=za[0], Aall=za[1], Ysum_allsnap=ysum, tsnap_all=tsnap, tgrid=TGRID, heatsum=heatsum,
    )
    with open(CACHE + ".bad.txt", "w") as fbad:
        fbad.writelines(f"{r} {msg}\n" for r, msg in sorted(bad))
    print("bad runs", len(bad), bad[:5])
    print("done", scal.shape, ys[:, keep].shape, "total mass", scal[:, 2].sum())
