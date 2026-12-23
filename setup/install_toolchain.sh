#!/usr/bin/env bash
# Install a private toolchain for ARTIS (gcc 16, Open MPI 5, zstd, make) with micromamba. No root, no conda needed.
#   bash install_toolchain.sh [--with-python]
# ENVDIR (default ~/enviroments/artis_env) gets bin/micromamba, env/ and activate.sh.
# --with-python adds ENVDIR/py: Python 3.13 with artistools, numpy, matplotlib and h5py for the scripts of model/ and plot/.
# SYSROOT (default 2.28) is the glibc version that the compiler builds for; it must not be newer than the glibc of
# the machines that run the programs (Red Hat 8: 2.28).
# Run it again at any time: it skips what is installed and repeats the tests.
set -euo pipefail
ENVDIR=${ENVDIR:-$HOME/enviroments/artis_env}
SYSROOT=${SYSROOT:-2.28}
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mkdir -p "$ENVDIR" && cd "$ENVDIR"

if [[ ! -x bin/micromamba ]]; then
  curl -fLs https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj bin/micromamba
fi
if [[ ! -x env/bin/mpicxx ]]; then
  bin/micromamba create -y -p "$ENVDIR/env" -c conda-forge gxx=16 openmpi=5 zstd make rsync "sysroot_linux-64=$SYSROOT"
fi
if [[ "${1:-}" == "--with-python" && ! -x py/bin/python ]]; then
  bin/micromamba create -y -p "$ENVDIR/py" -c conda-forge python=3.13 pip unzip zstd curl xz
  py/bin/python -m pip install -q artistools matplotlib h5py
fi
cp "$here/activate.sh" "$ENVDIR/activate.sh"
echo "wrote $ENVDIR/activate.sh"

source "$ENVDIR/activate.sh"
echo "--- compiler (should be g++ 16)"
mpicxx --version | head -1
echo "--- MPI test (should print the host name twice)"
mpirun -np 2 hostname
if command -v sinfo > /dev/null; then
  echo "--- Slurm partitions: name, nodes, cores per node, memory per node [MB], time limit, state"
  sinfo -o "%P %D %c %m %l %a" | head -20
fi
echo "load the toolchain with:  source $ENVDIR/activate.sh"
