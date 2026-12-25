"""Spectra of an ARTIS run in time windows, built directly from the escaped light packets.
  plot_run_spectra.py [RUNDIR] [--bins N] [--windows 0.5,1.5 1.5,4 4,10] [--title TEXT]
RUNDIR is the run folder [the current folder]; it needs packets/packets00_*.out.zst (the end of a run) and
light_curve.out.zst. Run it with a Python that has numpy and matplotlib; zstd must be on PATH.
The noise of a point is about 1/sqrt(packets in its bin), so more bins need more packets.
It writes RUNDIR/plots/run_spectra.{pdf,png} (run_spectra_<N>bins for N other than 15)."""
import argparse
import io, subprocess
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("rundir", nargs="?", default=".")
ap.add_argument("--bins", type=int, default=15, help="wavelength bins, equal in log wavelength from 1500 to 60000 angstrom")
ap.add_argument("--windows", nargs="+", default=["0.5,1.5", "1.5,4", "4,10"], help="time windows in days, each as T0,T1")
ap.add_argument("--title", default=None)
args = ap.parse_args()
run = Path(args.rundir).resolve()
INK, INK2, GRID, AXIS, BLUE, BAND = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0", "#cce3fd"
TYPE_ESCAPE, TYPE_RPKT = 32, 11
CLIGHT, DAY, LSUN = 2.99792458e10, 86400.0, 3.826e33
rows = []
for f in sorted((run / "packets").glob("packets00_*.out.zst")):
    txt = subprocess.run(["zstd", "-dc", str(f)], capture_output=True, text=True, check=True).stdout
    lines = txt.splitlines(); cols = lines[0].lstrip("#").split()
    rows.append(np.loadtxt(io.StringIO("\n".join(lines[1:]))))
a = np.vstack(rows); c = {n: i for i, n in enumerate(cols)}
p = a[(a[:, c["type_id"]] == TYPE_ESCAPE) & (a[:, c["escape_type_id"]] == TYPE_RPKT)]
pos = p[:, [c["posx"], c["posy"], c["posz"]]]; dirn = p[:, [c["dirx"], c["diry"], c["dirz"]]]
tarr = (p[:, c["escape_time"]] - (pos * dirn).sum(axis=1) / CLIGHT) / DAY  # arrival time at a distant observer [d]
# each rank's packets carry the whole energy of the model, so the sum over the ranks is divided by their number
lam = CLIGHT * 1e8 / p[:, c["nu_rf"]]; e = p[:, c["e_rf"]] / len(rows)
print("escaped light packets", len(p), " arrival time range [d]", tarr.min(), tarr.max())

# light curve from the packets, in the time bins of light_curve.out, to compare with that file
lcfile = np.loadtxt(io.StringIO(subprocess.run(["zstd", "-dc", str(run / "light_curve.out.zst")], capture_output=True, text=True, check=True).stdout))
nt = len(lcfile) if np.all(np.diff(lcfile[:, 0]) > 0) else int(np.argmax(np.diff(lcfile[:, 0]) <= 0)) + 1
lcfile = lcfile[:nt]  # some ARTIS versions append a second (comoving-frame) block with the same times
tmid = lcfile[:, 0]; inner = np.sqrt(tmid[1:] * tmid[:-1])
# the outer edges continue the logarithmic time grid of the run, whatever its start and end time
edges_t = np.concatenate([[tmid[0] ** 2 / inner[0]], inner, [tmid[-1] ** 2 / inner[-1]]])
lum = np.histogram(tarr, edges_t, weights=e)[0] / (np.diff(edges_t) * DAY) / LSUN
for t, l1, l2 in zip(tmid, lum, lcfile[:, 1]):
    print(f"  {t:7.3f} d   from packets {l1:9.3e}   light_curve.out {l2:9.3e} Lsun")

windows = [tuple(float(x) for x in w.split(",")) for w in args.windows]
NBINS = args.bins
edges = np.logspace(np.log10(1500), np.log10(60000), NBINS + 1)
gm = np.sqrt(edges[1:] * edges[:-1]); dln = np.diff(np.log(edges))
plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True})
fig, axs = plt.subplots(1, len(windows), figsize=(4.5 * len(windows), 4.0), constrained_layout=True, sharey=True, squeeze=False)
axs = axs[0]
ymax = 0.0
for ax, (t0, t1) in zip(axs, windows):
    sel = (tarr >= t0) & (tarr < t1)
    n = np.histogram(lam[sel], edges)[0]
    y = np.histogram(lam[sel], edges, weights=e[sel])[0] / ((t1 - t0) * DAY) / dln / LSUN  # lambda L_lambda
    err = np.where(n > 0, y / np.sqrt(np.maximum(n, 1)), 0)
    ok = n > 0
    ymax = max(ymax, y.max())
    ax.fill_between(gm[ok], (y - err)[ok], (y + err)[ok], color=BAND, lw=0)
    ax.plot(gm[ok], y[ok], color=BLUE, lw=2 if NBINS <= 20 else 1.5, marker="o", ms=5 if NBINS <= 20 else 3)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([2000, 5000, 10000, 20000, 50000]); ax.set_xticklabels(["2,000", "5,000", "10,000", "20,000", "50,000"]); ax.minorticks_off()
    ax.set_xlabel("wavelength, observer frame [angstrom]")
    ax.set_title(f"{t0:g} to {t1:g} days  ({sel.sum()} packets)", loc="left", color=INK, fontsize=10)
    print(f"window {t0}-{t1} d: packets {sel.sum()}, bins with packets {int(ok.sum())}, median packets per filled bin {np.median(n[ok]):.0f}, outside {sel.sum() - n.sum()}")
axs[0].set_ylabel("$\\lambda L_\\lambda$ [L$_\\odot$], all directions")
axs[0].set_ylim(ymax / 1.5e3, ymax * 1.8)
fig.suptitle(args.title or f"{run.name}: spectra from {len(p)} escaped light packets, {NBINS} bins (band = Monte Carlo noise, 1 sigma)", x=0.01, ha="left", color=INK, fontsize=11)
(run / "plots").mkdir(exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(run / "plots" / (f"run_spectra.{ext}" if NBINS == 15 else f"run_spectra_{NBINS}bins.{ext}"), dpi=150)
