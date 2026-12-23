#!/bin/bash
#SBATCH --job-name=artis
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --exclusive
#SBATCH --mem=240G
#SBATCH --time=24:00:00
#SBATCH --output=sn3d_%j.log
# An ARTIS run on one node. Submit in the run folder:  sbatch job.sh
# sn3d stops by itself before the time limit (-w, in hours: keep it a little below --time) and marks input.txt for
# the restart; this script then submits itself again. Every job must have the same --ntasks as the first one.
# The toolchain is $ARTIS_ACTIVATE [~/enviroments/artis_env/activate.sh]. Adapt the #SBATCH lines to the cluster.
source "${ARTIS_ACTIVATE:-$HOME/enviroments/artis_env/activate.sh}"
# one node only: no network transport between the ranks, and no UCX
export OMPI_MCA_pml=ob1
export OMPI_MCA_btl=self,sm
cd "$SLURM_SUBMIT_DIR"

# build on the compute node, because the build is tuned to the CPU it runs on
cp artisoptions.h artis/artisoptions.h
make -C artis -j 16 sn3d exspec > build.log 2>&1 || { echo "the build failed, see build.log"; tail -20 build.log; exit 1; }
cp -L artis/sn3d artis/exspec .

date -u +"start %FT%TZ on $(hostname) with $SLURM_NTASKS ranks"
time mpirun -np "$SLURM_NTASKS" ./sn3d -w 23
status=$?
date -u +"end %FT%TZ, sn3d status $status"
[[ $status == 0 ]] || exit $status
if grep -qs "RESTART_NEEDED" output_0-0.txt; then
  echo "not finished: submitting the next job"
  sbatch job.sh
elif grep -qs "No need for restart" output_0-0.txt; then
  echo "the run reached its last timestep"
fi
