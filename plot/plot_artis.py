#!/usr/bin/env python3
"""Plots of one or several ARTIS runs, one figure per quantity; several runs are drawn together for comparison.

  plot_artis.py [RUNDIR ...] [--names NAME ...] [SECTIONS] [options]

  RUNDIR ...      run folders [the current folder]. With two or more, each figure compares the models.
  --names A B ..  names of the models in the legends, one per RUNDIR [the folder names]

Sections (-name and --name both work; no section given means --all):
  --lightcurve    bolometric light curve and total energy deposition      light_curve.out, deposition.out
  --deposition    energy deposition by gamma rays, electrons, alphas      deposition.out
  --spectra       spectra in time windows                                 spec.out
  --emission      the ions that emit and absorb the spectrum              emission.out, absorption.out, compositiondata.txt
  --photometry    absolute AB magnitudes in broad bands                   spec.out
  --plasma        temperatures and electron density against velocity      job_from_ts*/estimators*.out, model.txt
  --ions          ion fractions of one element against velocity           job_from_ts*/estimators*.out, model.txt
  --angles        light curves by viewing angle (2D and 3D models; the    speclc_angle_res/light_curve_res_*.out
                  two hemispheres and all azimuths are averaged)
  --photosphere   velocity of the last interaction of the escaped light   packets/packets00_*.out
  --model         density and composition of the input model              model.txt
  --all           all of the above

Options:
  --windows 0.5,1.5 1.5,4 4,10   time windows in days for --spectra and --emission
  --times 0.5 2 6                times in days for --plasma and --ions (the nearest timestep of each model)
  --bins 50                      wavelength bins of --spectra and --emission (equal in log wavelength)
  --wavelengths 1500,60000       wavelength range in angstrom
  --element Sr                   element of --ions
  --nions 7                      ions with their own colour in --emission (at most 7; the others are summed)
  --bands g r i z J H K          bands of --photometry (top-hat bands, see BANDS below)
  --filter-dir DIR               DIR/<band>.txt or .dat (angstrom, transmission) replaces the top-hat of that band
  --out DIR                      output folder [RUNDIR/plots for one run, ./artis_compare_plots for several]
  --formats pdf png              file types
  --title TEXT                   text before the title of each figure

Files can be plain or compressed (.zst needs zstd on PATH or the Python module zstandard; .xz and .gz also work).
A model without the files of a section is left out of that figure, with a note on the terminal.
Needs numpy and matplotlib, Python 3.8 or newer. Each section is one function below, registered with @section."""
import argparse
import re
import shutil
import subprocess
import sys
import traceback
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# ---------------------------------------------------------------------------------------------- constants and style
CLIGHT, DAY, LSUN, MSUN, MPC = 2.99792458e10, 86400.0, 3.826e33, 1.989e33, 3.0856775814913673e24
TYPE_ESCAPE, TYPE_RPKT = 32, 11
INK, INK2, GRID, AXIS, OTHER = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]  # fixed order
SEQ5 = ["#84b9f3", "#519ced", "#257de0", "#1757ac", "#0e3d7e"]  # one hue, light to dark
# top-hat bands [angstrom]; they approximate the usual filters, --filter-dir gives real transmission curves
BANDS = OrderedDict([("u", (3200, 4000)), ("g", (4000, 5500)), ("r", (5500, 6900)), ("i", (6900, 8200)),
                     ("z", (8200, 9200)), ("y", (9200, 10500)), ("J", (11700, 13300)), ("H", (14900, 17800)),
                     ("K", (20000, 23000))])
ELSYMBOLS = ("n H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr "
             "Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W "
             "Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt "
             "Ds Rg Cn Nh Fl Mc Lv Ts Og").split()
ROMAN = ["0", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]

STYLE = {"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
         "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "legend.labelcolor": INK}
plt.rcParams.update({k: v for k, v in STYLE.items() if k in plt.rcParams})  # an old matplotlib lacks some keys


class Missing(Exception):
    """A run has no data for a plot; the run is left out of it."""


def note(text):
    print("    " + text)


# ---------------------------------------------------------------------------------------------- reading files
def find_file(path):
    """path itself or its compressed form, or None"""
    for ext in ("", ".zst", ".xz", ".gz"):
        p = Path(str(path) + ext)
        if p.exists():
            return p
    return None


def read_text(path):
    p = find_file(path)
    if p is None:
        raise Missing(f"no {Path(path).name}")
    if p.suffix == ".zst":
        if shutil.which("zstd"):
            return subprocess.run(["zstd", "-dc", str(p)], capture_output=True, text=True, check=True).stdout
        try:
            import zstandard
        except ImportError:
            raise SystemExit(f"{p} is zstd compressed: put zstd on PATH or install the Python module zstandard")
        with open(p, "rb") as f:
            return zstandard.ZstdDecompressor().stream_reader(f).read().decode()
    if p.suffix == ".xz":
        import lzma
        return lzma.open(p, "rt").read()
    if p.suffix == ".gz":
        import gzip
        return gzip.open(p, "rt").read()
    return p.read_text()


def numbers(text):
    """all numbers of a text without comment lines, as a flat array (much faster than np.loadtxt)"""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        try:
            return np.fromstring(text, sep=" ")
        except Exception:
            return np.array(text.split(), dtype=float)


def table(text):
    """a text table as a 2D array; lines that start with # are skipped"""
    lines = [l for l in text.splitlines() if l.strip() and not l.lstrip().startswith("#")]
    if not lines:
        raise Missing("empty table")
    return numbers("\n".join(lines)).reshape(len(lines), -1)


class Geometry:
    """The cells of model.txt on the full grid (index = modelgridindex of the estimators), sorted into radial shells.
    Velocities are in units of c, vol is the cell volume in velocity space [c^3], rho is at t_days."""

    def __init__(self, text):
        lines = text.splitlines()
        self.mirror, self.xlan, self.ye = False, None, None
        if lines[0].split()[:1] == ["format_version"]:
            hdr, i = {}, 1
            while "columns" not in hdr:
                tok = lines[i].split("#")[0].split(); i += 1
                if tok:
                    hdr[tok[0]] = tok[1:]
            cols = hdr["columns"]
            data = numbers("\n".join(lines[i:])).reshape(-1, len(cols))
            ids = data[:, 0].astype(int)
            coord = hdr["coordinates"][0]
            self.t_days, self.mirror = float(hdr["t_model_init_days"][0]), "mirror_plane" in hdr
            edges = lambda key: np.array(hdr[key], float) / (CLIGHT / 1e5)
            if coord.startswith("spherical"):
                re_ = edges("vel_r_edges_kmps")
                ce = np.array(hdr.get("costheta_edges", [-1, 1]), float)
                pe = np.array(hdr.get("phi_edges_radians", [0, 2 * np.pi]), float)
                nr, nc, nph = len(re_) - 1, len(ce) - 1, len(pe) - 1
                k = np.arange(nr * nc * nph); ir, ic, ip = k % nr, (k // nr) % nc, k // (nr * nc)
                self.vol = (re_[ir + 1] ** 3 - re_[ir] ** 3) / 3 * np.diff(ce)[ic] * np.diff(pe)[ip]
                self.vmid, self.shell, self.sedges = 0.5 * (re_[ir] + re_[ir + 1]), ir, re_
                self.spherical = nc * nph == 1
            elif coord == "cartesian3d":
                xe, ye, ze = edges("vel_x_edges_kmps"), edges("vel_y_edges_kmps"), edges("vel_z_edges_kmps")
                nx, ny, nz = len(xe) - 1, len(ye) - 1, len(ze) - 1
                k = np.arange(nx * ny * nz); ix, iy, iz = k % nx, (k // nx) % ny, k // (nx * ny)
                mid = lambda e, j: 0.5 * (e[j] + e[j + 1])
                self.vmid = np.sqrt(mid(xe, ix) ** 2 + mid(ye, iy) ** 2 + mid(ze, iz) ** 2)
                self.vol = np.diff(xe)[ix] * np.diff(ye)[iy] * np.diff(ze)[iz]
                self._radial_shells(xe[-1], max(nx // 2, 1))
            elif coord == "cylindrical2d":
                rc, ze = edges("vel_rcyl_edges_kmps"), edges("vel_z_edges_kmps")
                nrc, nz = len(rc) - 1, len(ze) - 1
                k = np.arange(nrc * nz); ir, iz = k % nrc, k // nrc
                self.vmid = np.hypot(0.5 * (rc[ir] + rc[ir + 1]), 0.5 * (ze[iz] + ze[iz + 1]))
                self.vol = np.pi * (rc[ir + 1] ** 2 - rc[ir] ** 2) * np.diff(ze)[iz]
                self._radial_shells(rc[-1], nrc)
            else:
                raise Missing(f"model.txt has the unknown coordinates {coord}")
            full = lambda v: np.bincount(ids, weights=v, minlength=len(self.vol))
            self.rho = full(data[:, 1])
        else:  # format version 1
            L = [l for l in lines if l.strip() and (not l.lstrip().startswith("#") or l.lstrip().startswith("#inputcellid"))]
            first, self.t_days, j = L[0].split(), float(L[1].split()[0]), 2
            kind = "cyl" if len(first) == 2 else ("cart" if len(L[2].split()) == 1 else "sph")
            if kind != "sph":
                vmax, j = float(L[2].split()[0]) / CLIGHT, 3
            cols = None
            if L[j].lstrip().startswith("#inputcellid"):
                cols, j = L[j].lstrip()[1:].split(), j + 1
            ncell = int(first[0]) * (int(first[1]) if kind == "cyl" else 1)
            data = numbers("\n".join(L[j:])).reshape(ncell, -1)
            if cols is None:
                cols = {"sph": "inputcellid vel_r_max_kmps logrho", "cyl": "inputcellid pos_rcyl_mid pos_z_mid rho",
                        "cart": "inputcellid pos_x_min pos_y_min pos_z_min rho"}[kind].split()
            cols = (cols + ["?"] * data.shape[1])[:data.shape[1]]
            cm = self.t_days * DAY * CLIGHT  # a position in cm at t_days -> velocity in c
            if kind == "sph":
                re_ = np.concatenate([[0.0], data[:, 1] / (CLIGHT / 1e5)])
                self.vol = 4 * np.pi / 3 * np.diff(re_ ** 3)
                self.vmid, self.shell, self.sedges = 0.5 * (re_[1:] + re_[:-1]), np.arange(ncell), re_
                self.rho = np.where(data[:, 2] > -90, 10.0 ** data[:, 2], 0.0)
            elif kind == "cyl":
                nrc, nz = int(first[0]), int(first[1])
                rmid, zmid = data[:, 1] / cm, data[:, 2] / cm
                self.vmid, self.vol = np.hypot(rmid, zmid), 2 * np.pi * rmid * (vmax / nrc) * (2 * vmax / nz)
                self.rho = data[:, 3]
                self._radial_shells(vmax, nrc)
            else:
                n = int(round(ncell ** (1 / 3))); dv = 2 * vmax / n
                self.vmid = np.sqrt(((data[:, 1:4] / cm + dv / 2) ** 2).sum(axis=1))
                self.vol, self.rho = np.full(ncell, dv ** 3), data[:, 4]
                self._radial_shells(vmax, max(n // 2, 1))
            self.spherical = kind == "sph"
            full = lambda v: v
        # composition columns
        lan = []
        for i, c in enumerate(cols):
            m = re.match(r"^X_([A-Za-z]{1,2})(\d+|_otherstable)$", c)
            if m and m[1].capitalize() in ELSYMBOLS and 57 <= ELSYMBOLS.index(m[1].capitalize()) <= 71:
                lan.append(i)
        if any(re.match(r"^X_[A-Za-z]{1,2}(\d+|_otherstable)$", c) for c in cols):
            self.xlan = full(data[:, lan].sum(axis=1)) if lan else np.zeros(len(self.vol))
        for name in ("Ye", "cellYe"):
            if name in cols:
                self.ye = full(data[:, cols.index(name)])
        self.smid = 0.5 * (self.sedges[1:] + self.sedges[:-1])
        self.mass_msun = (self.rho * self.vol).sum() * (self.t_days * DAY * CLIGHT) ** 3 * (2 if self.mirror else 1) / MSUN

    def _radial_shells(self, vmax, ns):
        self.sedges = np.linspace(0, vmax, ns + 1)
        s = np.floor(self.vmid / vmax * ns).astype(int)
        self.shell = np.where(s < ns, s, -1)  # the corners beyond vmax belong to no shell
        self.spherical = False

    def shell_mean(self, q, weight):
        """weighted mean of the cell values q in each shell"""
        ok = self.shell >= 0
        ns = len(self.smid)
        w = np.bincount(self.shell[ok], weights=weight[ok], minlength=ns)
        s = np.bincount(self.shell[ok], weights=(q * weight)[ok], minlength=ns)
        return np.where(w > 0, s / np.where(w > 0, w, 1), np.nan)

    def shell_median(self, cellvalues):
        """median over the cells of each shell; cellvalues is {modelgridindex: value}"""
        arr = np.full(len(self.vol), np.nan)
        for mgi, v in cellvalues.items():
            if mgi < len(arr):
                arr[mgi] = v
        out = np.full(len(self.smid), np.nan)
        for s in range(len(out)):
            v = arr[(self.shell == s) & np.isfinite(arr)]
            if len(v):
                out[s] = np.median(v)
        return out


class Run:
    """One run folder. Each method reads a file once and keeps the result."""

    def __init__(self, path, name):
        self.path, self.name, self._cache = Path(path).resolve(), name, {}
        self.color, self.ls = SERIES[0], "-"

    def _memo(self, key, make):
        if key not in self._cache:
            try:
                self._cache[key] = make()
            except Missing as e:
                self._cache[key] = e
        if isinstance(self._cache[key], Missing):
            raise self._cache[key]
        return self._cache[key]

    def text(self, name):
        return read_text(self.path / name)

    def lightcurve(self):
        """columns: time [d], luminosity [Lsun], comoving-frame luminosity [Lsun]"""
        def make():
            lc = table(self.text("light_curve.out"))
            back = np.where(np.diff(lc[:, 0]) <= 0)[0]  # old versions append a second block
            return lc[:back[0] + 1] if len(back) else lc
        return self._memo("lc", make)

    def timesteps(self):
        """columns: timestep, start, midpoint, width [d], for all timesteps of the model"""
        def make():
            try:
                return table(self.text("timesteps.out"))
            except Missing:  # rebuilt from the midpoints of the complete timesteps
                tmid = self.lightcurve()[:, 0]
                if len(tmid) < 2:
                    raise Missing("no timesteps.out")
                inner = np.sqrt(tmid[1:] * tmid[:-1])
                e = np.concatenate([[tmid[0] ** 2 / inner[0]], inner, [tmid[-1] ** 2 / inner[-1]]])
                return np.column_stack([np.arange(len(tmid)), e[:-1], tmid, np.diff(e)])
        return self._memo("ts", make)

    def deposition(self):
        """{column name: array}"""
        def make():
            txt = self.text("deposition.out")
            names = txt.splitlines()[0].lstrip("#").split()
            d = table(txt)
            return {n: d[:, i] for i, n in enumerate(names[:d.shape[1]])}
        return self._memo("dep", make)

    def spec(self):
        """nu [Hz] of the bins, width of the bins [Hz], time [d] of the columns, F_nu[bin, time] at 1 Mpc"""
        def make():
            txt = self.text("spec.out")
            head, rest = txt.split("\n", 1)
            t = np.array(head.split()[1:], float)
            d = numbers(rest).reshape(-1, len(t) + 1)
            nu = d[:, 0]; q = nu[1] / nu[0] - 1
            return nu, nu * q / (1 + q / 2), t, d[:, 1:]
        return self._memo("spec", make)

    def window_weights(self, t0, t1, n=None):
        """share of each of the first n timesteps in the time average over [t0, t1); None if no timestep is inside"""
        ts = self.timesteps()[:n]
        w = ts[:, 3] * ((ts[:, 2] >= t0) & (ts[:, 2] < t1))
        return w / w.sum() if w.sum() > 0 else None

    def spectrum(self, t0, t1, edges):
        """lambda L_lambda [Lsun] in the wavelength bins, averaged over the window; None outside the run"""
        nu, dnu, t, f = self.spec()
        w = self.window_weights(t0, t1, len(t))
        if w is None or len(w) != len(t):
            return None
        return lam_l_lam(nu, dnu, f @ w, edges)

    def composition(self):
        """[(Z, number of ion stages, lowest ion stage)] in the sequence of compositiondata.txt"""
        def make():
            L = [l.split() for l in self.text("compositiondata.txt").splitlines() if l.strip()]
            nel = int(L[0][0])
            return [(int(l[0]), int(l[1]), int(l[2])) for l in L[3:3 + nel]]
        return self._memo("comp", make)

    def emission_by_ion(self, windows, edges):
        """{("em" or "ab", window index, (Z, ion stage)): lambda L_lambda [Lsun]}; (0, 0) is free-free emission"""
        def make():
            comp, nu, dnu = self.composition(), self.spec()[0], self.spec()[1]
            nel, out = len(comp), {}
            for kind, fname in (("em", "emission.out"), ("ab", "absorption.out")):
                txt = self.text(fname)
                ncol = len(txt[:txt.index("\n")].split())
                arr = numbers(txt); del txt
                if arr.size % (len(nu) * ncol):
                    raise Missing(f"{fname} does not have a row for each of the {len(nu)} bins of spec.out")
                arr = arr.reshape(len(nu), -1, ncol)
                nper = nel * ((ncol - 1) // (2 * nel) if kind == "em" else ncol // nel)
                maxion = nper // nel
                for iw, (t0, t1) in enumerate(windows):
                    w = self.window_weights(t0, t1, arr.shape[1])
                    if w is None or len(w) != arr.shape[1]:
                        continue
                    r = lam_l_lam(nu, dnu, np.tensordot(arr, w, axes=([1], [0])), edges)
                    ion = r[:, :nper] + (r[:, nper:2 * nper] if kind == "em" else 0)
                    for e, (z, nions, low) in enumerate(comp):
                        for i in range(min(nions, maxion)):
                            if ion[:, e * maxion + i].any():
                                out[(kind, iw, (z, low + i))] = ion[:, e * maxion + i]
                    if kind == "em" and r[:, -1].any():
                        out[(kind, iw, (0, 0))] = r[:, -1]
            return out
        return self._memo(("emis", tuple(windows), tuple(edges)), make)

    def geometry(self):
        return self._memo("geom", lambda: Geometry(self.text("model.txt")))

    def timestep_at(self, t):
        """the complete timestep whose interval holds the time t [d], or None"""
        ts = self.timesteps()
        try:
            ncomplete = len(self.lightcurve())
        except Missing:
            ncomplete = len(ts)
        ts = ts[:ncomplete]
        inside = np.where((ts[:, 1] <= t) & (t < ts[:, 1] + ts[:, 3]))[0]
        return int(ts[inside[0], 0]) if len(inside) else None

    def estimators(self, timesteps, z):
        """{timestep: {"tdays": t, "cells": {modelgridindex: {TR, Te, W, nne, grey_depth}}, "pops": {mgi: {stage: n}}}}
        for the given timesteps; pops are the ion populations of the element z"""
        def make():
            files = sorted(f for f in self.path.glob("job_from_ts*/estimators*.out*") if f.suffix in (".out", ".zst", ".xz", ".gz"))
            files = files or sorted(f for f in self.path.glob("estimators*.out*") if f.suffix in (".out", ".zst", ".xz", ".gz"))
            if not files:
                raise Missing("no estimators files in job_from_ts*/")
            want, out = set(timesteps), {}
            zpat = re.compile(r"^populations\s+Z=\s*%d\s" % z)
            pair = re.compile(r"(\d+):\s*([0-9.eE+-]+)")
            for f in files:
                cur = None
                for line in read_text(f).splitlines():
                    if line.startswith("timestep"):
                        tok = line.split()
                        ts, cur = int(tok[1]), None
                        if ts in want and "EMPTYCELL" not in line:
                            d = dict(zip(tok[0::2], tok[1::2]))
                            block = out.setdefault(ts, {"tdays": float(d.get("tdays", "nan")), "cells": {}, "pops": {}})
                            cur = (block, int(d["modelgridindex"]))
                            block["cells"][cur[1]] = {k: float(d[k]) for k in ("TR", "Te", "W", "nne", "grey_depth") if k in d}
                    elif cur is not None and line.startswith("populations") and zpat.match(line):
                        cur[0]["pops"][cur[1]] = {int(s): float(v) for s, v in pair.findall(line.split("SUM")[0].split("=", 1)[1][4:])}
            return out
        return self._memo(("est", tuple(sorted(timesteps)), z), make)

    def angle_lightcurves(self):
        """time [d], luminosity[direction bin, time] [Lsun] of the 100 direction bins"""
        def make():
            files = [find_file(self.path / "speclc_angle_res" / f"light_curve_res_{i:02d}.out") for i in range(100)]
            if all(files):
                d = np.array([table(read_text(str(f).rsplit(".out", 1)[0] + ".out"))[:, :2] for f in files])
            elif find_file(self.path / "light_curve_res.out"):
                d = table(self.text("light_curve_res.out"))[:, :2]
                if len(d) % 100:
                    raise Missing("light_curve_res.out does not hold 100 direction bins")
                d = d.reshape(100, -1, 2)
            else:
                raise Missing("no speclc_angle_res/light_curve_res_*.out (written at the end of a 2D or 3D run)")
            return d[0, :, 0], d[:, :, 1]
        return self._memo("angles", make)

    def escaped_packets(self):
        """arrival time at the observer [d], velocity of the last interaction [c], energy, of the escaped light packets"""
        def make():
            files = sorted(f for f in (self.path / "packets").glob("packets00_*.out*") if f.suffix in (".out", ".zst", ".xz", ".gz"))
            if not files:
                raise Missing("no packets/packets00_*.out (written at the end of a run)")
            parts = []
            for f in files:
                head, rest = read_text(f).split("\n", 1)
                c = {n: i for i, n in enumerate(head.lstrip("#").split())}
                a = numbers(rest).reshape(-1, len(c))
                a = a[(a[:, c["type_id"]] == TYPE_ESCAPE) & (a[:, c["escape_type_id"]] == TYPE_RPKT) & (a[:, c["em_time"]] > 0)]
                pos, dirn = a[:, [c["posx"], c["posy"], c["posz"]]], a[:, [c["dirx"], c["diry"], c["dirz"]]]
                tarr = (a[:, c["escape_time"]] - (pos * dirn).sum(axis=1) / CLIGHT) / DAY
                vem = np.sqrt((a[:, [c["em_posx"], c["em_posy"], c["em_posz"]]] ** 2).sum(axis=1)) / a[:, c["em_time"]] / CLIGHT
                parts.append(np.column_stack([tarr, vem, a[:, c["e_rf"]]]))
            p = np.vstack(parts)
            return p[:, 0], p[:, 1], p[:, 2]
        return self._memo("pkts", make)


def lam_l_lam(nu, dnu, fnu, edges):
    """F_nu at 1 Mpc on the frequency bins (one column per process, or a vector) -> lambda L_lambda [Lsun] in the
    wavelength bins with the given edges [angstrom]"""
    f = fnu.reshape(len(nu), -1)
    lum = f * (dnu * 4 * np.pi * MPC ** 2 / LSUN)[:, None]
    idx = np.digitize(CLIGHT * 1e8 / nu, edges) - 1
    ok = (idx >= 0) & (idx < len(edges) - 1)
    out = np.zeros((len(edges) - 1, f.shape[1]))
    np.add.at(out, idx[ok], lum[ok])
    out /= np.diff(np.log(edges))[:, None]
    return out[:, 0] if fnu.ndim == 1 else out


def weighted_quantiles(x, w, qs):
    o = np.argsort(x)
    cw = np.cumsum(w[o]) - 0.5 * w[o]
    return np.interp(qs, cw / w.sum(), x[o])


# ---------------------------------------------------------------------------------------------- figure helpers
SECTIONS = OrderedDict()


def section(name, summary):
    def register(fn):
        SECTIONS[name] = (fn, summary)
        return fn
    return register


def get(run, method, *a):
    """run.method(*a), or None with a note if the run has no such data"""
    try:
        return method(*a)
    except Missing as e:
        note(f"{run.name}: {e}, left out")
        return None


def new_fig(nrows, ncols, width=4.5, height=3.8, **kw):
    fig, axs = plt.subplots(nrows, ncols, figsize=(max(width * ncols, 6.5), height * nrows + 0.5), squeeze=False,
                            constrained_layout=True, **kw)
    return fig, axs


def model_handles(runs):
    return [Line2D([], [], color=r.color, ls=r.ls, lw=2, label=r.name) for r in runs]


def finish(fig, args, title, runs, handles=None, legend_title=None):
    """title, and the legend below the panels: of the models (when there are several), or the given handles"""
    if handles is None and len(runs) > 1:
        handles = model_handles(runs)
    if len(runs) == 1 and title:
        title = f"{runs[0].name}: {title}"
    fig.suptitle(((args.title + " ") if args.title else "") + title, x=0.01, ha="left", color=INK, fontsize=11)
    if handles:
        kw = dict(handles=handles, ncol=min(len(handles), 5), title=legend_title, fontsize=9, title_fontsize=8)
        try:
            fig.legend(loc="outside lower center", **kw)  # below the panels, clear of the title
        except ValueError:  # matplotlib before 3.7 cannot keep room for it: inside the first panel instead
            fig.axes[0].legend(handles=handles, title=legend_title, fontsize=8, title_fontsize=8, loc="best")
    return fig


def panel_title(ax, text):
    ax.set_title(text, loc="left", color=INK, fontsize=10)


def time_axis(ax):
    ax.set_xscale("log"); ax.set_xlabel("time since merger [days]")


def wavelength_axis(ax, edges):
    ax.set_xscale("log"); ax.set_xlim(edges[0], edges[-1])
    ticks = [t for t in (1000, 2000, 5000, 10000, 20000, 50000, 100000) if edges[0] <= t <= edges[-1]]
    ax.set_xticks(ticks); ax.set_xticklabels([f"{t:,}" for t in ticks]); ax.minorticks_off()
    ax.set_xlabel("wavelength [angstrom]")


def wavelength_edges(args, run=None):
    return np.geomspace(args.wavelengths[0], args.wavelengths[1], args.bins + 1)


def log_limits(ax, values, decades=3.0):
    """y limits of a log axis: from the largest value down by the given number of decades at most"""
    v = np.concatenate([np.ravel(x) for x in values]) if values else np.array([])
    v = v[np.isfinite(v) & (v > 0)]
    if len(v):
        ax.set_ylim(max(v.min() / 1.5, v.max() / 10 ** decades), v.max() * 1.8)


def window_label(t0, t1):
    return f"{t0:g} to {t1:g} days"


# ---------------------------------------------------------------------------------------------- the sections
@section("lightcurve", "bolometric light curve and total energy deposition")
def plot_lightcurve(runs, args):
    fig, axs = new_fig(1, 2)
    done, vals = False, [[], []]
    for r in runs:
        lc, dep = get(r, r.lightcurve), get(r, r.deposition)
        if lc is not None:
            ok = lc[:, 1] > 0
            axs[0, 0].plot(lc[ok, 0], lc[ok, 1], color=r.color, ls=r.ls, lw=2); vals[0].append(lc[ok, 1]); done = True
        if dep is not None and "total_dep_Lsun" in dep:
            ok = dep["total_dep_Lsun"] > 0
            axs[0, 1].plot(dep["tmid_days"][ok], dep["total_dep_Lsun"][ok], color=r.color, ls=r.ls, lw=2)
            vals[1].append(dep["total_dep_Lsun"][ok]); done = True
    if not done:
        return None
    for ax, text, v in zip(axs[0], ("Light that escapes (observer time)", "Energy deposited in the ejecta"), vals):
        time_axis(ax); ax.set_yscale("log"); ax.set_ylabel("luminosity [L$_\\odot$]"); panel_title(ax, text)
        log_limits(ax, v, 5)
    return finish(fig, args, "bolometric light curve and energy deposition", runs)


@section("deposition", "energy deposition by gamma rays, electrons and alpha particles")
def plot_deposition(runs, args):
    panels = [("gammadep_Lsun", "Gamma rays, deposited"), ("elecdep_Lsun", "Electrons, deposited"),
              ("alphadep_Lsun", "Alpha particles, deposited"), ("spfission_dep_discrete_Lsun", "Fission fragments, deposited")]
    deps = [(r, get(r, r.deposition)) for r in runs]
    deps = [(r, d) for r, d in deps if d is not None]
    panels = [(c, t) for c, t in panels if any(c in d and (d[c] > 0).any() for _, d in deps)]
    if not panels:
        return None
    fig, axs = new_fig(1, len(panels) + 1, width=4.0)
    for ax, (c, text) in zip(axs[0], panels):
        vals = []
        for r, d in deps:
            if c in d:
                ok = d[c] > 0
                ax.plot(d["tmid_days"][ok], d[c][ok], color=r.color, ls=r.ls, lw=2); vals.append(d[c][ok])
        time_axis(ax); ax.set_yscale("log"); ax.set_ylabel("luminosity [L$_\\odot$]"); panel_title(ax, text); log_limits(ax, vals, 5)
    ax = axs[0, -1]
    for r, d in deps:
        if "eps_gamma_Lsun" in d and "gammadep_Lsun" in d:
            ok = d["eps_gamma_Lsun"] > 0
            ax.plot(d["tmid_days"][ok], d["gammadep_Lsun"][ok] / d["eps_gamma_Lsun"][ok], color=r.color, ls=r.ls, lw=2)
    time_axis(ax); ax.set_ylim(bottom=0); ax.set_ylabel("deposited / emitted"); panel_title(ax, "Gamma rays, share deposited")
    return finish(fig, args, "energy deposition by channel", runs)


@section("spectra", "spectra in time windows")
def plot_spectra(runs, args):
    edges = wavelength_edges(args); gm = np.sqrt(edges[1:] * edges[:-1])
    fig, axs = new_fig(1, len(args.windows), sharey=True)
    done, vals = False, []
    for r in runs:
        if get(r, r.spec) is None:
            continue
        for ax, (t0, t1) in zip(axs[0], args.windows):
            y = r.spectrum(t0, t1, edges)
            if y is None:
                note(f"{r.name}: no complete timestep in {window_label(t0, t1)}")
                continue
            ok = y > 0
            ax.plot(gm[ok], y[ok], color=r.color, ls=r.ls, lw=1.5 if args.bins > 30 else 2); vals.append(y[ok]); done = True
    if not done:
        return None
    for ax, (t0, t1) in zip(axs[0], args.windows):
        wavelength_axis(ax, edges); ax.set_yscale("log"); panel_title(ax, window_label(t0, t1))
    axs[0, 0].set_ylabel("$\\lambda L_\\lambda$ [L$_\\odot$], all directions")
    log_limits(axs[0, 0], vals)
    return finish(fig, args, f"spectra, time averages, {args.bins} bins", runs)


@section("emission", "the ions that emit and absorb the spectrum")
def plot_emission(runs, args):
    edges = wavelength_edges(args); gm = np.sqrt(edges[1:] * edges[:-1])
    data = [(r, get(r, r.emission_by_ion, args.windows, edges)) for r in runs]
    data = [(r, d) for r, d in data if d]
    if not data:
        return None
    score = {}
    for _, d in data:
        for (kind, iw, key), y in d.items():
            score[key] = score.get(key, 0.0) + y.sum()
    top = sorted(sorted(score, key=score.get, reverse=True)[:min(args.nions, 7)])  # colour follows the ion
    color = {key: SERIES[i] for i, key in enumerate(top)}
    name = lambda key: "thermal (free-free)" if key == (0, 0) else f"{ELSYMBOLS[key[0]]} {ROMAN[key[1]] if key[1] < len(ROMAN) else key[1]}"
    fig, axs = new_fig(len(data), len(args.windows), height=3.3, sharex=True, sharey="col")
    for row, (r, d) in zip(axs, data):
        for iw, (ax, (t0, t1)) in enumerate(zip(row, args.windows)):
            for kind, sign in (("em", 1), ("ab", -1)):
                ys = [d.get((kind, iw, key), np.zeros(len(gm))) for key in top]
                rest = sum((y for (k, w, key), y in d.items() if k == kind and w == iw and key not in color), np.zeros(len(gm)))
                ax.stackplot(gm, [sign * y for y in ys] + [sign * rest], colors=[color[k] for k in top] + [OTHER],
                             edgecolor="white", linewidth=0.3)
            total = r.spectrum(t0, t1, edges)
            if total is not None:
                ax.plot(gm, total, color=INK, lw=1)
            ax.axhline(0, color=AXIS, lw=0.8)
            wavelength_axis(ax, edges); ax.set_xlabel("")
            panel_title(ax, (f"{r.name}, " if len(runs) > 1 else "") + window_label(t0, t1))
        row[0].set_ylabel("$\\lambda L_\\lambda$ [L$_\\odot$]")
    for ax in axs[-1]:
        ax.set_xlabel("wavelength [angstrom]")
    handles = [Patch(color=color[k], label=name(k)) for k in top] + [Patch(color=OTHER, label="other ions"),
                                                                    Line2D([], [], color=INK, lw=1, label="spectrum")]
    return finish(fig, args, "last emission (up) and last absorption (down) by ion", [r for r, _ in data] if len(data) == 1 else runs, handles)


@section("photometry", "absolute AB magnitudes in broad bands")
def plot_photometry(runs, args):
    unknown = [b for b in args.bands if b not in BANDS and not (args.filter_dir and filter_file(args.filter_dir, b))]
    if unknown:
        raise Missing(f"unknown bands {unknown}: the top-hat bands are {' '.join(BANDS)}, others need --filter-dir")
    ncol = min(len(args.bands), 4); nrow = -(-len(args.bands) // ncol)
    fig, axs = new_fig(nrow, ncol, width=3.4, height=3.0, sharex=True, sharey=True)
    done, tophat = False, []
    for r in runs:
        s = get(r, r.spec)
        if s is None:
            continue
        nu, dnu, t, f = s
        lam = CLIGHT * 1e8 / nu
        for ax, b in zip(axs.flat, args.bands):
            ff = filter_file(args.filter_dir, b) if args.filter_dir else None
            if ff:
                tab = table(ff.read_text()); o = np.argsort(tab[:, 0])
                trans = np.interp(lam, tab[o, 0], tab[o, 1], left=0, right=0)
            else:
                trans = ((lam >= BANDS[b][0]) & (lam < BANDS[b][1])).astype(float); tophat.append(b)
            w = trans * dnu / nu  # photon-counting mean of F_nu
            fmean = (f * w[:, None]).sum(axis=0) / w.sum() * (1e6 / 10) ** 2  # at 10 pc
            ok = fmean > 0
            ax.plot(t[ok], -2.5 * np.log10(fmean[ok]) - 48.6, color=r.color, ls=r.ls, lw=2); done = True
    if not done:
        return None
    for ax, b in zip(axs.flat, args.bands):
        text = b if b not in tophat else f"{b}  ({BANDS[b][0]:,} to {BANDS[b][1]:,} $\\AA$)"
        panel_title(ax, text); ax.set_xscale("log")
    for ax in axs.flat[len(args.bands):]:
        ax.set_visible(False)
    for ax in axs[-1]:
        ax.set_xlabel("time since merger [days]")
    for ax in axs[:, 0]:
        ax.set_ylabel("absolute magnitude [AB]")
    lo, hi = sorted(axs[0, 0].get_ylim())
    axs[0, 0].set_ylim(min(hi, lo + 10), lo)  # bright at the top; at most 10 mag below the brightest point
    return finish(fig, args, "band light curves" + (" (top-hat bands)" if tophat else ""), runs)


def filter_file(folder, band):
    for ext in (".txt", ".dat"):
        p = Path(folder) / (band + ext)
        if p.exists():
            return p
    return None


def profiles(runs, args, z):
    """[(run, geometry, {requested time: estimator block})] for the runs that have estimators and a model"""
    out = []
    for r in runs:
        g = get(r, r.geometry)
        if g is None or get(r, r.timesteps) is None:
            continue
        ts = {t: r.timestep_at(t) for t in args.times}
        for t, n in ts.items():
            if n is None:
                note(f"{r.name}: no complete timestep at {t:g} d")
        est = get(r, r.estimators, [n for n in ts.values() if n is not None], z)
        if est is not None:
            out.append((r, g, {t: est[n] for t, n in ts.items() if n in est}))
    return out


@section("plasma", "temperatures and electron density against velocity")
def plot_plasma(runs, args):
    data = profiles(runs, args, 0)
    if not any(blocks for _, _, blocks in data):
        return None
    rows = [("Te", "electron temperature [K]"), ("TR", "radiation temperature [K]"), ("nne", "electron density [cm$^{-3}$]")]
    fig, axs = new_fig(len(rows), len(args.times), width=4.0, height=2.9, sharex=True, sharey="row")
    for i, (key, label) in enumerate(rows):
        vals = []
        for j, t in enumerate(args.times):
            ax = axs[i, j]
            for r, g, blocks in data:
                if t in blocks:
                    y = g.shell_median({mgi: c[key] for mgi, c in blocks[t]["cells"].items() if key in c})
                    ax.plot(g.smid, y, color=r.color, ls=r.ls, lw=2, marker="o" if len(g.smid) < 40 else None, ms=3); vals.append(y)
            ax.set_yscale("log")
            if i == 0:
                panel_title(ax, f"{t:g} days")
            if i == len(rows) - 1:
                ax.set_xlabel("radial velocity [c]")
        axs[i, 0].set_ylabel(label); log_limits(axs[i, 0], vals, 6)
    axs[0, 0].set_xlim(left=0)
    return finish(fig, args, "plasma state by shell (median over the angles)", runs)


@section("ions", "ion fractions of one element against velocity")
def plot_ions(runs, args):
    sym = args.element.capitalize()
    if sym not in ELSYMBOLS:
        raise Missing(f"unknown element {args.element}")
    z = ELSYMBOLS.index(sym)
    data = [(r, g, b) for r, g, b in profiles(runs, args, z)
            if any(sum(p.values()) > 0 for blk in b.values() for p in blk["pops"].values())]
    for r in runs:
        if r not in [d[0] for d in data]:
            note(f"{r.name}: no {sym} populations at these times, left out")
    if not data:
        note(f"no model has populations of {sym}")
        return None
    stages = sorted({s for _, _, b in data for blk in b.values() for p in blk["pops"].values() for s in p})[:8]
    color = {s: SERIES[i] for i, s in enumerate(stages)}
    fig, axs = new_fig(len(data), len(args.times), width=4.0, height=2.9, sharex=True, sharey=True)
    for row, (r, g, blocks) in zip(axs, data):
        for ax, t in zip(row, args.times):
            panel_title(ax, (f"{r.name}, " if len(runs) > 1 else "") + f"{t:g} days")
            if t not in blocks:
                continue
            pops = blocks[t]["pops"]
            for s in stages:
                y = g.shell_median({mgi: p.get(s, 0.0) / sum(p.values()) for mgi, p in pops.items() if sum(p.values()) > 0})
                ax.plot(g.smid, y, color=color[s], lw=2, marker="o" if len(g.smid) < 40 else None, ms=3)
        row[0].set_ylabel(f"share of {sym}")
    for ax in axs[-1]:
        ax.set_xlabel("radial velocity [c]")
    axs[0, 0].set_ylim(-0.03, 1.03); axs[0, 0].set_xlim(left=0)
    handles = [Line2D([], [], color=color[s], lw=2, label=f"{sym} {ROMAN[s] if s < len(ROMAN) else s}") for s in stages]
    return finish(fig, args, f"ion stages of {sym} by shell (median over the angles)", [r for r, _, _ in data] if len(data) == 1 else runs, handles)


@section("angles", "light curves by viewing angle (2D and 3D models)")
def plot_angles(runs, args):
    data = []
    for r in runs:
        g = get(r, r.geometry) if find_file(r.path / "model.txt") else None
        if g is not None and g.spherical:
            note(f"{r.name}: spherical model, no viewing angle dependence, left out")
            continue
        d = get(r, r.angle_lightcurves)
        if d is not None:
            data.append((r, d))
    if not data:
        return None
    fig, axs = new_fig(1, len(data), sharey=True)
    vals = []
    for ax, (r, (t, lum)) in zip(axs[0], data):
        bycos = lum.reshape(10, 10, -1).mean(axis=1)  # mean over the azimuth; cos(theta) bin 0 starts at -1
        for k in range(5):  # k = 0: the equator, k = 4: the poles; the two hemispheres are averaged
            y = 0.5 * (bycos[4 - k] + bycos[5 + k]); ok = y > 0
            ax.plot(t[ok], y[ok], color=SEQ5[k], lw=2); vals.append(y[ok])
        time_axis(ax); ax.set_yscale("log"); panel_title(ax, r.name)
    axs[0, 0].set_ylabel("isotropic-equivalent luminosity [L$_\\odot$]"); log_limits(axs[0, 0], vals, 5)
    names = ["equator, |cos $\\theta$| < 0.2", "0.2 to 0.4", "0.4 to 0.6", "0.6 to 0.8", "pole, 0.8 to 1"]
    handles = [Line2D([], [], color=SEQ5[k], lw=2, label=names[k]) for k in range(5)]
    return finish(fig, args, "light curve by viewing angle", [], handles)


@section("photosphere", "velocity of the last interaction of the escaped light")
def plot_photosphere(runs, args):
    fig, axs = new_fig(1, 1, width=6.5)
    ax, done = axs[0, 0], False
    for r in runs:
        p = get(r, r.escaped_packets)
        if p is None:
            continue
        tarr, vem, e = p
        if len(tarr) < 40:
            note(f"{r.name}: only {len(tarr)} escaped light packets, left out")
            continue
        edges = np.geomspace(*np.quantile(tarr, [0.005, 0.995]), 15)
        x, q = [], []
        for t0, t1 in zip(edges[:-1], edges[1:]):
            m = (tarr >= t0) & (tarr < t1)
            if m.sum() >= 20:
                x.append(np.sqrt(t0 * t1)); q.append(weighted_quantiles(vem[m], e[m], [0.16, 0.5, 0.84]))
        if not x:
            continue
        q = np.array(q)
        ax.fill_between(x, q[:, 0], q[:, 2], color=r.color, alpha=0.15, lw=0)
        ax.plot(x, q[:, 1], color=r.color, ls=r.ls, lw=2, marker="o", ms=4); done = True
    if not done:
        return None
    time_axis(ax); ax.set_xlabel("arrival time at the observer [days]"); ax.set_ylabel("velocity of the last interaction [c]")
    ax.set_ylim(bottom=0); panel_title(ax, "Median over the escaped light, band = 16 to 84 %")
    return finish(fig, args, "where the escaping light last interacted", runs)


@section("model", "density and composition of the input model")
def plot_model(runs, args):
    data = [(r, get(r, r.geometry)) for r in runs]
    data = [(r, g) for r, g in data if g is not None]
    if not data:
        return None
    panels = [("rho", "Density, scaled to 1 day", "density [g cm$^{-3}$]")]
    if any(g.xlan is not None and g.xlan.any() for _, g in data):
        panels.append(("xlan", "Lanthanides", "mass fraction"))
    if any(g.ye is not None for _, g in data):
        panels.append(("ye", "Electron fraction", "Y$_e$"))
    fig, axs = new_fig(1, len(panels))
    for ax, (key, text, label) in zip(axs[0], panels):
        vals = []
        for r, g in data:
            if key == "rho":
                y = g.shell_mean(g.rho * g.t_days ** 3, g.vol)
            elif getattr(g, key) is None:
                continue
            else:
                y = g.shell_mean(getattr(g, key), g.rho * g.vol)
            y = np.where(y > 0, y, np.nan) if key != "ye" else y
            ax.plot(g.smid, y, color=r.color, ls=r.ls, lw=2, marker="o" if len(g.smid) < 40 else None, ms=3); vals.append(y)
        if key != "ye":
            ax.set_yscale("log"); log_limits(ax, vals, 8)
        ax.set_xlim(left=0); ax.set_xlabel("radial velocity [c]"); ax.set_ylabel(label); panel_title(ax, text)
    for r, g in data:
        note(f"{r.name}: model at {g.t_days:g} d, mass {g.mass_msun:.4g} Msun, outer velocity {g.sedges[-1]:.3g} c")
    return finish(fig, args, "input model by shell (mass-weighted over the angles)", runs)


# ---------------------------------------------------------------------------------------------- command line
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, usage=argparse.SUPPRESS)
    ap.add_argument("rundirs", nargs="*", default=["."])
    ap.add_argument("--names", "-names", nargs="+", default=None)
    for name, (_, summary) in SECTIONS.items():
        ap.add_argument("--" + name, "-" + name, action="store_true", help=summary)
    ap.add_argument("--all", "-all", action="store_true")
    ap.add_argument("--windows", nargs="+", default=["0.5,1.5", "1.5,4", "4,10"])
    ap.add_argument("--times", nargs="+", type=float, default=[0.5, 2.0, 6.0])
    ap.add_argument("--bins", type=int, default=50)
    ap.add_argument("--wavelengths", default="1500,60000")
    ap.add_argument("--element", default="Sr")
    ap.add_argument("--nions", type=int, default=7)
    ap.add_argument("--bands", nargs="+", default=["g", "r", "i", "z", "J", "H", "K"])
    ap.add_argument("--filter-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--formats", nargs="+", default=["pdf", "png"])
    ap.add_argument("--title", default=None)
    args = ap.parse_args()
    args.windows = [tuple(float(x) for x in w.split(",")) for w in args.windows]
    args.wavelengths = tuple(float(x) for x in args.wavelengths.split(","))

    paths = [Path(p).resolve() for p in args.rundirs]
    for p in paths:
        if not p.is_dir():
            sys.exit(f"{p} is not a folder")
    if args.names and len(args.names) != len(paths):
        sys.exit(f"--names has {len(args.names)} names for {len(paths)} run folders")
    names = args.names or [p.name for p in paths]
    if not args.names and len(set(names)) < len(names):  # same folder name: add the parent folders that differ
        depth = 2
        while len(set(names)) < len(names) and depth < 8:
            names = ["/".join(p.parts[-depth:]) for p in paths]; depth += 1
    if len(paths) > 2 * len(SERIES):
        sys.exit(f"at most {2 * len(SERIES)} models in one comparison")
    runs = [Run(p, n) for p, n in zip(paths, names)]
    for i, r in enumerate(runs):  # the first 8 models have their own colour; a second 8 repeat them dashed
        r.color, r.ls = SERIES[i % len(SERIES)], "-" if i < len(SERIES) else "--"

    chosen = [s for s in SECTIONS if getattr(args, s)]
    if args.all or not chosen:
        chosen = list(SECTIONS)
    # each spectrum bin of ARTIS must fit into a wavelength bin
    native = None
    for r in runs:
        try:
            nu = r.spec()[0]
            n = int(np.log(args.wavelengths[1] / args.wavelengths[0]) / np.log(nu[1] / nu[0]))
            native = n if native is None else min(native, n)
        except Missing:
            pass
    if native is not None and args.bins > native // 2 and {"spectra", "emission"} & set(chosen):
        print(f"--bins {args.bins} is finer than half the {native} bins of spec.out in this range: using {native // 2}")
        args.bins = native // 2

    out = Path(args.out) if args.out else (runs[0].path / "plots" if len(runs) == 1 else Path("artis_compare_plots"))
    out.mkdir(parents=True, exist_ok=True)
    failed = []
    for s in chosen:
        print(f"[{s}]")
        try:
            fig = SECTIONS[s][0](runs, args)
        except Missing as e:
            note(str(e)); fig = None
        except Exception:
            traceback.print_exc(); failed.append(s); continue
        if fig is None:
            note("no data: no figure"); plt.close("all")
            continue
        for ext in args.formats:
            fig.savefig(out / f"artis_{s}.{ext}", dpi=150)
        plt.close("all")
        note(f"wrote {out / ('artis_' + s)}.{{{','.join(args.formats)}}}")
    if failed:
        sys.exit("failed: " + " ".join(failed))


if __name__ == "__main__":
    main()
