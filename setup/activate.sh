# Load the ARTIS toolchain (gcc, Open MPI, zstd) that install_toolchain.sh put beside this file:  source activate.sh
# Paths are taken from where this file sits, so the toolchain folder can be reached under any path.
ARTIS_ENV_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PATH=$ARTIS_ENV_DIR/env/bin:$PATH
# These tell Open MPI where it sits, in case the folder is reached under another path than at the installation.
export OPAL_PREFIX=$ARTIS_ENV_DIR/env
export PRTE_PREFIX=$ARTIS_ENV_DIR/env
export PMIX_PREFIX=$ARTIS_ENV_DIR/env
export OMPI_CXX=x86_64-conda-linux-gnu-g++
export LD_LIBRARY_PATH=$ARTIS_ENV_DIR/env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export FI_PROVIDER=tcp
# /dev/shm in the container is only 63 MB, too small for the shared-memory windows of sn3d.
# ARTIS_SHM_DIR can name any local folder with enough space.
# Without ARTIS_SHM_DIR: the first of /dev/shm, the temp folder and a folder beside this file that has
# ARTIS_SHM_MIN_GB (default 8) free; if none has, the one with the most free space.
if [[ -z "${ARTIS_SHM_DIR:-}" ]]; then
  _best= ; _bestkb=-1
  for _d in /dev/shm "${TMPDIR:-/tmp}" "$ARTIS_ENV_DIR/shm"; do
    mkdir -p "$_d" 2>/dev/null || continue
    [[ -w "$_d" ]] || continue
    _kb=$(df -Pk "$_d" | awk 'NR==2 {print $4}')
    if (( _kb >= ${ARTIS_SHM_MIN_GB:-8} * 1024 * 1024 )); then _best=$_d; _bestkb=$_kb; break; fi
    if (( _kb > _bestkb )); then _best=$_d; _bestkb=$_kb; fi
  done
  ARTIS_SHM_DIR=$_best/ompi_shm_$(id -u)
  unset _best _bestkb _d _kb
fi
export ARTIS_SHM_DIR
mkdir -p "$ARTIS_SHM_DIR"
export OMPI_MCA_osc_sm_backing_directory=$ARTIS_SHM_DIR
export OMPI_MCA_btl_sm_backing_directory=$ARTIS_SHM_DIR
export OMPI_MCA_osc_rdma_backing_directory=$ARTIS_SHM_DIR
# single host: no TCP transport between ranks needed
export OMPI_MCA_btl=self,sm
# the UCX one-sided component only prints errors here (tests/runtest.sh also turns it off)
export OMPI_MCA_osc=^ucx
