#!/bin/bash
#SBATCH --job-name=artis_check
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --mem=80G
#SBATCH --time=00:40:00
#SBATCH --output=check_%j.log
# Build ARTIS and check the input of a run without starting it (sn3d -c writes only into the folder inputcheck).
# Submit in the run folder:  sbatch job_check.sh     Result: the lines "input check: ..." at the end of check_<jobid>.log
# One of them gives the peak memory of a rank, which sets how many ranks fit on a node.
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

time mpirun -np "$SLURM_NTASKS" ./sn3d -c
echo "--- result"
grep -h "input check" inputcheck/output_0-0.txt 2> /dev/null | tail -12
