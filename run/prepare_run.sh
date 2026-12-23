#!/usr/bin/env bash
# Make an ARTIS run folder for a kilonova model in LTE: options, input.txt, links to the code and the atomic data.
#   prepare_run.sh RUNDIR --model MODEL.txt [options]
#     --artis DIR       the ARTIS clone                  [~/software/artis]
#     --atomic DIR      the atomic database folder       [~/software/artisatomic/artis_files_rprocess]
#     --packets N       NUM_PACKETS                      [1e6]
#     --tmin D, --tmax D, --ntimesteps N   the time grid in days   [0.1, 100, 70]
#     --preset NAME     the artisoptions_NAME.h of the clone to start from   [kilonova_lte]
# The options are the preset with NUM_PACKETS and USE_LUT_PHOTOION = true (lookup tables for the photoionisation
# rates, as in the test runs). The run is LTE throughout and starts a new simulation.
# The observer light curve ends near 0.4 * tmax, because of the light travel time across the ejecta.
# It starts nothing. Afterwards: run_local.sh in RUNDIR on a workstation, or sbatch job_check.sh / job.sh on a cluster.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ARTIS=$HOME/software/artis; ATOMIC=$HOME/software/artisatomic/artis_files_rprocess
PACKETS=1e6; TMIN=0.1; TMAX=100; NTS=70; PRESET=kilonova_lte; MODEL=; RUNDIR=
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL=$2; shift 2 ;;
    --artis) ARTIS=$2; shift 2 ;;
    --atomic) ATOMIC=$2; shift 2 ;;
    --packets) PACKETS=$2; shift 2 ;;
    --tmin) TMIN=$2; shift 2 ;;
    --tmax) TMAX=$2; shift 2 ;;
    --ntimesteps) NTS=$2; shift 2 ;;
    --preset) PRESET=$2; shift 2 ;;
    -h|--help) sed -n '2,13p' "${BASH_SOURCE[0]}"; exit 0 ;;
    -*) echo "unknown option $1" >&2; exit 1 ;;
    *) RUNDIR=$1; shift ;;
  esac
done
[[ -n "$RUNDIR" && -n "$MODEL" ]] || { echo "usage: prepare_run.sh RUNDIR --model MODEL.txt [options]; -h shows them" >&2; exit 1; }
ARTIS=$(readlink -f "$ARTIS"); ATOMIC=$(readlink -f "$ATOMIC"); MODEL=$(readlink -f "$MODEL")

missing=0
for f in "$ARTIS/data" "$ARTIS/Makefile" "$ARTIS/artisoptions_$PRESET.h" "$MODEL" "$ATOMIC/adata.txt" "$ATOMIC/transitiondata.txt" "$ATOMIC/phixsdata_v2.txt" "$ATOMIC/compositiondata.txt"; do
  if [[ ! -e "$f" ]]; then echo "missing: $f" >&2; missing=1; fi
done
[[ $missing == 0 ]] || { echo "give the clone with --artis and the atomic database (setup/build_atomic_data.sh) with --atomic" >&2; exit 1; }
mkdir -p "$RUNDIR" && cd "$RUNDIR"
if ls job_from_ts* packets gridsave_ts*.tmp > /dev/null 2>&1; then
  echo "$PWD already holds the output of a run; prepare_run.sh is for a new run folder" >&2; exit 1
fi

ln -sfn "$ARTIS" artis
for f in adata.txt transitiondata.txt phixsdata_v2.txt compositiondata.txt; do ln -sfn "$ATOMIC/$f" "$f"; done
[[ "$MODEL" -ef model.txt ]] || cp "$MODEL" model.txt
cp "$here/job.sh" "$here/job_check.sh" .

sed -E "s/(NUM_PACKETS = )[^;]*/\\1$PACKETS/; s/(USE_LUT_PHOTOION = )[^;]*/\\1true/" "artis/artisoptions_$PRESET.h" > artisoptions.h
echo "--- $PWD/artisoptions.h (from artisoptions_$PRESET.h)"
grep -E 'NUM_PACKETS =|MINTEMP =|MAXTEMP =|RATECOEFF_TABLESIZE =|USE_LUT_PHOTOION =' artisoptions.h

nts=$(printf '%-25s' "$NTS"); range=$(printf '%-25s' "$(printf '%03d %03d' 0 "$NTS")"); days=$(printf '%-25s' "$TMIN $TMAX")
sed -e "s/@NTS@/$nts/; s/@RANGE@/$range/; s/@DAYS@/$days/" > input.txt <<'EOF'
1281360349               #  0: pre_zseed: specific random number seed if > 0 or random if zero or negative
@NTS@#  1: ntimesteps: number of timesteps
@RANGE@#  2: timestep_start timestep_finish: timestep number range start (inclusive) and stop (not inclusive)
@DAYS@#  3: tmin_days tmax_days: start and end times [day]
1.33  1.330000001        #  4: UNUSED nusyn_min_mev nusyn_max_mev: lowest and highest frequency to synthesise [MeV]
80                       #  5: UNUSED nsyn_time: number of times for synthesis
3. 0.037                 #  6: UNUSED start and end times for synthesis
3                        #  7: UNUSED (now autodetected) model.txt number of dimensions (1, 2, or 3)
4                        #  8: UNUSED compute r-light curve (1: no estimators, 2: thin cells, 3: thick cells, 4: gamma-ray heating)
1                        #  9: UNUSED n_out_it: number of iterations
1.0                      # 10: UNUSED change speed of light by some factor. Change constants.h CLIGHT_PROP instead
-1                       # 11: UNUSED gamma_kappagrey: if >0: use grey opacity for gammas, if <0: use detailed opacity
0 0 1                    # 12: UNUSED syn_dir: x, y, and z components of unit vector (now always 0,0,1)
4                        # 13: UNUSED opacity_case: opacity choice
1.0e-10                  # 14: UNUSED rho_crit_para: free parameter for calculation of rho_crit
-1                       # 15: UNUSED debug_packet: (>=0: activate debug output for packet id, <0: ignore)
0                        # 16: simulation_continued_from_saved: (0: start new simulation, 1: continue from gridsave and packets files)
1e-6                     # 17: UNUSED rfcut: wavelength at which the radiation field switches from the nebular approximation to LTE.
999                      # 18: num_lte_timesteps
0.0 0                    # 19: optical_depth_is_thick num_grey_timesteps
-1                       # 20: UNUSED max_bf_continua: (ignored; all bound-free continua are included)
3                        # 21: nprocs_exspec: the number of packet files, one for each sn3d rank. sn3d sets this at the start of a new run.
1                        # 22: UNUSED do_emission_res: this is always true for exspec, sometimes true during sn3d
0.001 1000               # 23: UNUSED kpktdiffusion_timescale n_kpktdiffusion_timesteps: now set in kpkt.cc
EOF
cp input.txt input-newrun.txt
echo "--- input.txt"
sed -n '2,4p;17p' input.txt | cut -c1-100
echo "ready: $PWD"
