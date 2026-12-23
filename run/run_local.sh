#!/usr/bin/env bash
# Run ARTIS on a workstation, detached from the terminal so that it survives closing it. Call it in the run folder.
#   run_local.sh [-n NP] [-q] [--steps N] [--overwrite]     a new run from timestep 0 (all timesteps, or the first N)
#   run_local.sh [-q] --continue                            go on from the last saved timestep to the last one
#   run_local.sh --build-only                               only compile sn3d and exspec for artisoptions.h
#     -n NP        MPI ranks of a new run [3]. A continued run always uses the rank count it started with.
#     -q           do not show the logs after the start (without -q, Ctrl-C ends only the display, never the run)
#     --overwrite  needed for a new run in a folder that holds the output of an earlier run, which is deleted
# sn3d is compiled first if it is missing or older than artisoptions.h. Output: sn3d_stdout.log (new run) or
# sn3d_stdout_continue.log, and the ARTIS logs in job_from_ts*/. Follow a run with status.sh; stop it with: pkill -f ./sn3d
# The toolchain is $ARTIS_ACTIVATE [artis_env/activate.sh beside this repository, or ~/enviroments/artis_env/activate.sh].
set -euo pipefail
self=$(readlink -f "${BASH_SOURCE[0]}")
repo=$(dirname "$(dirname "$self")")
args=("$@")
NP=3; QUIET=0; STEPS=; MODE=new; OVERWRITE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    -n) NP=$2; shift 2 ;;
    -q) QUIET=1; shift ;;
    --steps) STEPS=$2; shift 2 ;;
    --continue) MODE=continue; shift ;;
    --overwrite) OVERWRITE=1; shift ;;
    --build-only) MODE=build; shift ;;
    -h|--help) sed -n '2,12p' "$self"; exit 0 ;;
    *) echo "unknown argument $1; -h shows the usage" >&2; exit 1 ;;
  esac
done
for f in input.txt input-newrun.txt artisoptions.h model.txt artis/Makefile; do
  [[ -e $f ]] || { echo "$PWD is not a prepared run folder: $f is missing (see prepare_run.sh)" >&2; exit 1; }
done
ACT=${ARTIS_ACTIVATE:-}
[[ -n "$ACT" ]] || { ACT=$(dirname "$repo")/artis_env/activate.sh; [[ -f "$ACT" ]] || ACT=$HOME/enviroments/artis_env/activate.sh; }
[[ -f "$ACT" ]] || { echo "no toolchain: set ARTIS_ACTIVATE to the activate.sh of setup/install_toolchain.sh" >&2; exit 1; }

for pid in $(pgrep -x sn3d || true); do
  if [[ "$(readlink "/proc/$pid/cwd" 2>/dev/null)" -ef "$PWD" ]]; then
    echo "sn3d is already running in this folder (pid $pid); stop it first with: pkill -f ./sn3d" >&2; exit 1
  fi
done

ntimesteps=$(awk 'NR==2 {print $1 + 0}' input.txt)
if [[ $MODE == continue ]]; then
  tsstart=$(awk 'NR==3 {print $1 + 0}' input.txt)
  contflag=$(awk 'NR==17 {print $1}' input.txt)
  NP=$(awk 'NR==22 {print $1}' input.txt)
  if [[ "$contflag" != 1 || "$tsstart" -lt 1 ]]; then
    echo "input.txt does not describe a run to continue (timestep_start $tsstart, simulation_continued_from_saved $contflag)" >&2; exit 1
  fi
  if [[ ! -f "gridsave_ts$tsstart.tmp" || ! -f "packets_0000_ts$tsstart.tmp" ]]; then
    echo "the restart files of timestep $tsstart (gridsave_ts$tsstart.tmp, packets_*_ts$tsstart.tmp) are missing" >&2; exit 1
  fi
  (( tsstart < ntimesteps )) || { echo "the run is already at its last timestep" >&2; exit 1; }
  log=sn3d_stdout_continue.log; joblog=$(printf 'job_from_ts%04d/output_0-0.txt' "$tsstart")
elif [[ $MODE == new ]]; then
  tsstart=0; log=sn3d_stdout.log; joblog=job_from_ts0000/output_0-0.txt
  tsfinish=${STEPS:-$ntimesteps}
  (( tsfinish >= 1 && tsfinish <= ntimesteps )) || { echo "--steps must be from 1 to $ntimesteps" >&2; exit 1; }
  if ls job_from_ts* packets/packets* gridsave_ts*.tmp > /dev/null 2>&1 && [[ $OVERWRITE == 0 ]]; then
    echo "this folder holds the output of an earlier run. Go on with --continue, or delete it with --overwrite" >&2; exit 1
  fi
fi

if [[ $MODE != build && -z "${ARTIS_DETACHED:-}" ]]; then
  ARTIS_DETACHED=1 setsid nohup "$self" "${args[@]}" >> "$log.new" 2>&1 < /dev/null &
  echo "started in the background from timestep $tsstart; it goes on if you close this terminal"
  [[ $QUIET == 1 ]] && exit 0
  echo "showing $log and the log of rank 0; Ctrl-C stops this display, the run goes on"
  sleep 3
  exec tail -n +1 -F "$log" "$joblog" 2> /dev/null
fi
if [[ $MODE != build ]]; then
  if [[ $MODE == new ]]; then mv -f "$log.new" "$log"; else cat "$log.new" >> "$log" && rm -f "$log.new"; fi
  exec >> "$log" 2>&1
fi

source "$ACT"
if [[ ! -x sn3d || artisoptions.h -nt sn3d || $MODE == build ]]; then
  echo "compiling sn3d and exspec for artisoptions.h (build.log)"
  cp artisoptions.h artis/artisoptions.h
  make -C artis -j "$(nproc)" sn3d exspec > build.log 2>&1 || { echo "the build failed; the end of build.log:"; tail -20 build.log; rm -f artis/artisoptions.h; exit 1; }
  cp -L artis/sn3d artis/exspec .
  rm -f artis/artisoptions.h
fi
[[ $MODE == build ]] && { ls -l sn3d exspec; exit 0; }

# files left in the shared-memory folder by an aborted run take space there; remove them if no MPI job of this user is running
pgrep -u "$(id -u)" -x 'sn3d|prterun|mpirun|prted' > /dev/null || rm -f "$ARTIS_SHM_DIR"/*
echo "shared-memory folder: $ARTIS_SHM_DIR ($(df -Ph "$ARTIS_SHM_DIR" | awk 'NR==2 {print $4}') free)"
if [[ $MODE == new ]]; then
  rm -rf inputcheck ./*.out.zst ./*.tmp job_from_ts* packets speclc_angle_res output_*.txt
  cp input-newrun.txt input.txt
  tslast=$((tsfinish - 1))
else
  tsfinish=$ntimesteps; tslast=$((ntimesteps - 1))
fi
# line 2 of input.txt (the third line): the timestep range of this job
range=$(printf '%-25s' "$(printf '%03d %03d' "$tsstart" "$tsfinish")")
sed -i -E "3s/^[^#]*/$range/" input.txt
[[ $MODE == new ]] && cp input.txt input-newrun.txt
date -u +"start %FT%TZ  timesteps $tsstart to $tslast on $NP ranks"
time mpirun --oversubscribe -np "$NP" ./sn3d
date -u +"end %FT%TZ"
