#!/usr/bin/env bash
# Build the ARTIS atomic database for r-process ejecta on the cluster, from public data only.
# It needs the toolchain of install_toolchain.sh (ENVDIR, default ~/enviroments/artis_env) and internet access,
# so on a cluster run it on the login node:
#   bash build_atomic_data.sh            the database of the four public sets (55 million lines)
#   bash build_atomic_data.sh --mons     a second database that adds the Mons set: the lanthanides La-Lu in the
#                                        ion stages V-VII (Carvajal Gallego+24), roughly 780 million more lines
# It can be run again after a stop: finished downloads are skipped, and the Mons download continues where it stopped.
# Result: $ROOT/artisatomic/artis_files_rprocess/{adata.txt,transitiondata.txt,phixsdata_v2.txt,compositiondata.txt}
#         with --mons: $ROOT/artisatomic/artis_files_rprocess_mons/ (the first database is left as it is)
# Disk: about 10 GB of downloads (17 GB at the peak) and 2 GB of output under $ROOT.
#       --mons adds a 21.7 GB download and an output of roughly 30 GB (estimated from the line count, not measured).
# The Mons build was never finished on the workstation: it holds one ion's lines in memory at a time (about 7 GB
# there, up to Eu V) and has no line cap. If the login node stops it, run the same command in a batch job; the
# build step needs no internet once the downloads are there.
set -euo pipefail
MONS=0
for a in "$@"; do
  case "$a" in
    --mons) MONS=1 ;;
    -h|--help) sed -n '2,15p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown option $a" >&2; exit 1 ;;
  esac
done
ENVDIR=${ENVDIR:-$HOME/enviroments/artis_env}
ROOT=${ROOT:-$HOME/software}
ARTISATOMIC_COMMIT=4bbe396284227c4013f102eaa09ccd2e12603097   # the version this recipe was tested with

source "$ENVDIR/activate.sh"

# 1. Python 3.13 with the tools of the download scripts (artisatomic needs Python >= 3.13)
if [[ ! -x "$ENVDIR/py/bin/python" ]]; then
  "$ENVDIR/bin/micromamba" create -y -p "$ENVDIR/py" -c conda-forge python=3.13 pip unzip zstd curl xz
fi
export PATH="$ENVDIR/py/bin:$PATH"

# 2. artisatomic
mkdir -p "$ROOT" && cd "$ROOT"
[[ -d artisatomic/.git ]] || git clone https://github.com/artis-mcrt/artisatomic.git
cd artisatomic
git checkout -q "$ARTISATOMIC_COMMIT"
python -m pip install -q -e .
makeartisatomicfiles --version

# 3. the data sets (the scripts of the repository; each one skips what it already has)
echo "=== CMFGEN (Hillier)";           (cd atomic-data-hillier && bash ./setup_cmfgen_data.sh)
echo "=== Japan-Lithuania (Tanaka)";   (cd atomic-data-tanaka-jplt && bash ./setup_jplt_data.sh)
echo "=== Floers+25";                  bash atomic-data-floers25/setup_floers25_data.sh

echo "=== Kurucz"
cd atomic-data-kurucz
if [[ ! -d zztar || -z "$(ls zztar 2>/dev/null)" ]]; then
  curl -fL --retry 3 -o zztar.tar.part http://kurucz.harvard.edu/linelists/gfall/zztar && mv zztar.tar.part zztar.tar
  mkdir -p zztar && tar -xf zztar.tar -C zztar
fi
# the measured-line files of Sr II-III, Y I-II and Zr I-III
for ion in 3801 3802 3900 3901 4000 4001 4002; do
  f=extendedatoms/gf$ion.lines
  if [[ ! -s $f ]]; then
    curl -fL --retry 3 -o "$f.part" "http://kurucz.harvard.edu/atoms/$ion/gf$ion.lines" && mv "$f.part" "$f"
  fi
done
# Zr I: artisatomic rejects a line whose two levels have the same energy. Take such lines out and keep them beside the file.
f=extendedatoms/gf4000.lines
if [[ ! -f extendedatoms/gf4000_removed_zero_energy_lines.txt ]]; then
  awk 'substr($0, 25, 12) + 0 == substr($0, 53, 12) + 0' "$f" > extendedatoms/gf4000_removed_zero_energy_lines.txt
  awk 'substr($0, 25, 12) + 0 != substr($0, 53, 12) + 0' "$f" > "$f.tmp" && mv "$f.tmp" "$f"
  echo "removed $(wc -l < extendedatoms/gf4000_removed_zero_energy_lines.txt) zero-energy lines from gf4000.lines (4 on the local machine)"
fi
cd ..

if [[ $MONS == 1 ]]; then
  echo "=== Mons (Carvajal Gallego+24), lanthanides V-VII"
  # artisatomic reads the two zip archives in place. Sizes from the Zenodo record 10635803.
  fetch_mons() {   # file name, size in bytes
    local f=atomic-data-mons/$1 size=$2
    if [[ -f $f ]]; then echo "$1 is there, skipped"; return; fi
    if [[ "$(stat -c %s "$f.part" 2> /dev/null || echo 0)" != "$size" ]]; then
      curl -fL --retry 5 --retry-delay 10 -C - -o "$f.part" "https://zenodo.org/records/10635803/files/$1" \
        || { echo "the download of $1 stopped; run the script again and it continues" >&2; exit 1; }
    fi
    [[ "$(stat -c %s "$f.part")" == "$size" ]] \
      || { echo "$f.part has $(stat -c %s "$f.part") bytes, not $size; delete it and run the script again" >&2; exit 1; }
    mv "$f.part" "$f"
  }
  fetch_mons outglv_Ln_V--VII.zip 8293079
  fetch_mons outggf_Ln_V--VII.zip 21719318924
  python - <<'EOF'
import zipfile
for f in ("outglv_Ln_V--VII.zip", "outggf_Ln_V--VII.zip"):
    n = len(zipfile.ZipFile("atomic-data-mons/" + f).infolist())
    print(f, "holds", n, "ions")
    assert n == 45, "expected 45 ions; delete the archive and run the script again"
EOF
fi

# 4. the ion selection that artisatomic builds from the data sets that are present, then the database
makeartisatomicfiles --listions > ions_rprocess.json
python - <<'EOF'
import json
from collections import Counter
d = json.load(open("ions_rprocess.json"))
print(len(d), "elements,", sum(len(i) for _, i in d), "ions:", dict(Counter(h for _, ions in d for _, h in ions)))
print("the local build had 85 elements, 346 ions: cmfgen 102, tanakajplt 208, floers25calib 27, kurucz 7, adas 1, floers25uncalib 1")
EOF

if [[ $MONS == 1 ]]; then
  # the same selection plus the stages V-VII of La-Lu from Mons (the built-in selection does not add them)
  python - <<'EOF'
import json
d = json.load(open("ions_rprocess.json"))
for z, ions in d:
    if 57 <= z <= 71:
        assert max(s for s, _ in ions) == 4, f"Z={z} does not end at stage IV: {ions}"
        ions += [[s, "mons"] for s in (5, 6, 7)]
assert sum(h == "mons" for _, ions in d for _, h in ions) == 45
json.dump(d, open("ions_rprocess_mons.json", "w"), separators=(",", ":"))
print("with Mons:", len(d), "elements,", sum(len(i) for _, i in d), "ions (391 expected)")
EOF
  echo "free space here: $(df -h --output=avail . | tail -1 | tr -d ' ')  (the output needs roughly 30 GB)"
  echo "=== building the database with Mons (not timed before; follow it with: tail -f $PWD/build_rprocess_mons.log)"
  makeartisatomicfiles -ionhandlersfile ions_rprocess_mons.json --output-folder artis_files_rprocess_mons > build_rprocess_mons.log 2>&1 \
    || { echo "the build failed; the end of build_rprocess_mons.log:"; tail -20 build_rprocess_mons.log; exit 1; }
  ls -l artis_files_rprocess_mons
  echo "the Mons ions have no photoionisation tables (artisatomic cannot estimate them for this set)"
  echo "done: $PWD/artis_files_rprocess_mons   (use it with: prepare_run.sh RUNDIR --model MODEL.txt --atomic $PWD/artis_files_rprocess_mons)"
  exit 0
fi
echo "=== building the database (about 5 minutes)"
makeartisatomicfiles -ionhandlersfile ions_rprocess.json --output-folder artis_files_rprocess > build_rprocess.log 2>&1 \
  || { echo "the build failed; the end of build_rprocess.log:"; tail -20 build_rprocess.log; exit 1; }
ls -l artis_files_rprocess
echo "the local build: adata.txt 21.7 MB, transitiondata.txt 1881 MB, phixsdata_v2.txt 100.7 MB"
echo "done: $PWD/artis_files_rprocess"
