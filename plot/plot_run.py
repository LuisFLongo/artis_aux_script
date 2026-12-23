"""Overview of an ARTIS run: energy budget, temperature by shell, and cells at a temperature limit.
  plot_run.py [RUNDIR] [--title TEXT]        RUNDIR: the run folder [the current folder]
Run it with a Python that has numpy and matplotlib (e.g. the artistools one); zstd must be on PATH.
It reads deposition.out.zst, light_curve.out.zst, job_from_ts*/estimators_allranks.out.zst and, for the velocity
grid, model.txt (a spherical model). The temperature limits come from artisoptions.h of the run folder.
It writes RUNDIR/plots/run_overview.{pdf,png}."""
import argparse
import io, re, subprocess
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("rundir", nargs="?", default=".")
ap.add_argument("--title", default=None)
args = ap.parse_args()
run = Path(args.rundir).resolve()
def zread(name):
    return subprocess.run(["zstd", "-dc", str(run / name)], capture_output=True, text=True, check=True).stdout

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"
SEQ = ["#84b9f3", "#257de0", "#0e3d7e"]  # one hue, light to dark = early to late

dep = np.loadtxt(io.StringIO(zread("deposition.out.zst")), comments="#", usecols=(1, 3))
lc = np.loadtxt(io.StringIO(zread("light_curve.out.zst")), usecols=(0, 1))

edges = None
with open(run / "model.txt") as f:
    for line in f:
        if line.startswith("vel_r_edges_kmps"):
            edges = np.array(line.split()[1:], float)
        if line.startswith("columns"):
            break
if edges is None:
    raise SystemExit("model.txt has no vel_r_edges_kmps line: this plot needs a spherical model")
vmid = 0.5 * (edges[1:] + edges[:-1]) / 299792.458
nr = len(vmid)
pat = re.compile(r"^timestep (\d+) modelgridindex (\d+) .*? TR ([\d.e+-]+) Te ([\d.e+-]+) .*? tdays +([\d.]+)")
te = {}; tdays = {}
for line in "\n".join(zread(str(f.relative_to(run))) for f in sorted(run.glob("job_from_ts*/estimators_allranks.out.zst"))).splitlines():
    if line.startswith("timestep"):
        m = pat.match(line)
        if m:
            ts, mgi = int(m[1]), int(m[2])
            te.setdefault(ts, {})[mgi] = float(m[4]); tdays[ts] = float(m[5])
nts = max(te) + 1
MINT, MAXT = 500.0, 150000.0  # the limits of the kilonova LTE preset, if artisoptions.h is not in the run folder
if (run / "artisoptions.h").exists():
    opt = (run / "artisoptions.h").read_text()
    MINT = float(re.search(r"MINTEMP = ([\d.e+]+)", opt)[1]); MAXT = float(re.search(r"MAXTEMP = ([\d.e+]+)", opt)[1])
    npk = re.search(r"NUM_PACKETS = ([\d.e+]+)", opt)[1]
else:
    npk = "?"
nang = (max(max(c) for c in te.values()) + nr) // nr

plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})
fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.2), constrained_layout=True)

ax = axs[0]
ax.plot(dep[:, 0], dep[:, 1], color=BLUE, lw=2, marker="o", ms=5)
esc = lc[:, 1] > 0
ax.plot(lc[esc, 0], lc[esc, 1], color=ORANGE, lw=2, marker="o", ms=5)
ax.set_yscale("log"); ax.set_xlabel("time since merger [days]"); ax.set_ylabel("luminosity [L$_\\odot$]")
ax.set_title("Trapped early, then the light leaks out", loc="left", color=INK, fontsize=10)
i = min(6, len(dep) - 1)
ax.annotate("energy deposited", (dep[i, 0], dep[i, 1]), xytext=(10, 6), textcoords="offset points", color=INK)
if esc.any():
    i = min(3, esc.sum() - 1)
    ax.annotate("light escaping", (lc[esc][i, 0], lc[esc][i, 1]), xytext=(0, -16), textcoords="offset points", color=INK)
ax.set_xscale("log"); ax.set_xlim(dep[0, 0] * 0.93, dep[-1, 0] * 1.07)

ax = axs[1]
for ts, col in zip([0, nts // 2, nts - 1], SEQ):
    arr = np.full((nr, nang), np.nan)
    for mgi, v in te[ts].items():
        arr[mgi % nr, mgi // nr] = v
    med = np.nanmedian(arr, axis=1)
    ax.plot(vmid, med, color=col, lw=2, label=f"{tdays[ts]:.2f} d")
ax.axhline(MAXT, color=AXIS, lw=1, ls="--"); ax.axhline(MINT, color=AXIS, lw=1, ls="--")
ax.text(vmid[-1], MAXT * 0.9, f"run's cap, {MAXT:,.0f} K", ha="right", va="top", color=INK2, fontsize=8)
ax.text(0.01, MINT * 1.08, f"run's floor, {MINT:,.0f} K", ha="left", va="bottom", color=INK2, fontsize=8)
ax.legend(title="time since merger", loc="lower left", bbox_to_anchor=(0.0, 0.12), frameon=False, labelcolor=INK, title_fontsize=8, fontsize=9)
ax.set_yscale("log"); ax.set_ylim(MINT * 0.7, MAXT * 1.5); ax.set_xlim(0, edges[-1] / 299792.458)
ax.set_xlabel("radial velocity [c]"); ax.set_ylabel("electron temperature [K]")
ax.set_title("Temperature by shell (median over angles)", loc="left", color=INK, fontsize=10)

ax = axs[2]
t = [tdays[ts] for ts in range(nts)]
cap = [100 * np.mean([v >= MAXT for v in te[ts].values()]) for ts in range(nts)]
flo = [100 * np.mean([v <= MINT for v in te[ts].values()]) for ts in range(nts)]
ax.plot(t, cap, color=BLUE, lw=2, marker="o", ms=5); ax.plot(t, flo, color=ORANGE, lw=2, marker="o", ms=5)
i = min(2, nts - 1)
ax.annotate(f"at the {MAXT:,.0f} K cap", (t[i], cap[i]), xytext=(8, 2), textcoords="offset points", color=INK)
i = max(nts - 8, 0)
ax.annotate(f"at the {MINT:,.0f} K floor", (t[i], flo[i]), xytext=(-8, 6), textcoords="offset points", ha="right", color=INK)
ax.set_ylim(0, 105); ax.set_xscale("log"); ax.set_xlim(dep[0, 0] * 0.93, dep[-1, 0] * 1.07)
ax.set_xlabel("time since merger [days]"); ax.set_ylabel("cells [%]")
ax.set_title("Cells pinned at a temperature limit", loc="left", color=INK, fontsize=10)

fig.suptitle(args.title or f"{run.name}: ARTIS run, {nts} timesteps to {t[-1]:.1f} d, {npk} packets", x=0.01, ha="left", color=INK, fontsize=11)
(run / "plots").mkdir(exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(run / "plots" / f"run_overview.{ext}", dpi=150)
print("cap %", np.round(cap, 1)); print("floor %", np.round(flo, 1)); print("ncells", [len(te[ts]) for ts in range(nts)])
