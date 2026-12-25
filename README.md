# artis_aux_script

Helper scripts for running the [ARTIS](https://github.com/artis-mcrt/artis) radiative transfer code on kilonova
ejecta: installing a toolchain without root, building the atomic data, making the ejecta model from tracers,
preparing and running a simulation on a workstation or a Slurm cluster, and plotting the result.

Each script starts with a comment that gives its usage and options.

## Layout

| Path | Purpose |
|---|---|
| `setup/install_toolchain.sh` | gcc 16, Open MPI 5, zstd via micromamba into `~/enviroments/artis_env`; `--with-python` adds Python 3.13 with artistools, matplotlib, h5py |
| `setup/activate.sh` | loads that toolchain (`install_toolchain.sh` copies it beside the environment) |
| `setup/build_atomic_data.sh` | clones artisatomic, downloads the CMFGEN, Japan-Lithuania, Floers+25 and Kurucz data, builds the r-process database (85 elements, 346 ions, 55 million lines); `--mons` builds a second database that adds the Mons lanthanides V-VII (391 ions, roughly 780 million more lines) |
| `model/tracers2artis.py` | ARTIS `model.txt` from tracer trajectories and their WinNet runs |
| `model/mock_model.py` | an analytic 3D mock model for tests |
| `run/prepare_run.sh` | makes a run folder: options from an ARTIS preset, `input.txt`, links to code and atomic data |
| `run/run_local.sh` | workstation run, detached from the terminal; new, first N timesteps, or continue |
| `run/job_check.sh`, `run/job.sh` | Slurm: input check, and the run with automatic resubmission |
| `run/status.sh` | timestep, phase and expected end of a run, from its logs |
| `plot/plot_run.py` | energy budget, temperature by shell, cells at a temperature limit |
| `plot/plot_run_spectra.py` | spectra in time windows from the escaped packets, with the Monte Carlo noise |
| `plot/plot_artis.py` | one figure per quantity (light curve, deposition, spectra, emitting ions, photometry, plasma state, ion stages, viewing angles, last-interaction velocity, input model); several run folders are compared in each figure |

## From nothing to a run

```sh
git clone https://github.com/artis-mcrt/artis.git ~/software/artis
bash setup/install_toolchain.sh --with-python          # once per machine
bash setup/build_atomic_data.sh                        # once per machine; about 10 GB of downloads
python model/tracers2artis.py WINNETDIR -o modeldir    # or bring a model.txt
bash run/prepare_run.sh ~/runs/myrun --model modeldir/model.txt --packets 1e6 --tmax 100 --ntimesteps 70
cd ~/runs/myrun
```

Then on a workstation:

```sh
~/software/artis_aux_script/run/run_local.sh -n 3           # or --steps 10 for a short test
~/software/artis_aux_script/run/status.sh -w
```

or on a Slurm cluster (adapt the `#SBATCH` lines of the two job scripts first):

```sh
sbatch job_check.sh      # builds on a compute node and reports the memory of a rank
sbatch job.sh
```

and afterwards:

```sh
python plot/plot_run.py ~/runs/myrun
python plot/plot_run_spectra.py ~/runs/myrun --bins 100
python plot/plot_artis.py ~/runs/myrun --all                                  # every figure, into ~/runs/myrun/plots
python plot/plot_artis.py ~/runs/a ~/runs/b --names "model A" "model B" -spectra -emission
```

## Measured on the BLH 1 h model (1112 cells, full line list, 3 ranks on a 12-core workstation)

- Memory: about 4 GB shared by the ranks of a node plus about 2 GB per rank (`sn3d -c` reported a peak of 6.1 GB for one rank); 240 bytes per packet.
- Grid update: about 204 s per timestep, independent of the packet count.
- Packet propagation with 1e4 packets: 0.8 h for 40 timesteps (0.1 to 20 d), nearly all of it before 1 day.
- 1e4 packets, 40 timesteps: 3.3 h in total. 2e6 packets did not finish the first timestep in 54 minutes.
- The observer light curve ended at 0.42 of the simulated end time (light travel time across the 0.6 c boundary).
- With a temperature range of 1000 to 20000 K most cells sat on a limit; `prepare_run.sh` uses the 500 to 150000 K of the kilonova LTE preset.

## Not tested

`install_toolchain.sh`, the download half of `build_atomic_data.sh`, and the two Slurm job scripts have not been run
end to end as they are here. Their steps were run by hand, and the database build was reproduced bit for bit from
the downloaded data.

The `--mons` build has never finished anywhere: two workstation attempts stopped partway with no error in the log.
Its download step (with continuation) and its ion selection were tested; the output size and the memory of an ARTIS
run with that database are estimates.
