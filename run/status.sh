#!/usr/bin/env bash
# Where an ARTIS run is: timestep, phase, time per timestep and the expected end. It only reads the logs.
#   status.sh [-w] [RUNDIR]      RUNDIR: the run folder [the current folder]
#   -w   repeat every 30 s (Ctrl-C to leave; the run is not touched)
watch=0
if [[ "${1:-}" == "-w" ]]; then watch=1; shift; fi
cd "${1:-.}" || exit 1
if [[ ! -f input.txt ]]; then echo "no input.txt in $PWD: give the run folder"; exit 1; fi
report() {
  local log ntimesteps tsfinish now
  log=$(ls -t job_from_ts*/output_0-0.txt 2>/dev/null | head -1)
  if [[ -z "$log" ]]; then echo "no run log in $PWD"; return; fi
  ntimesteps=$(awk 'NR==2 {print $1 + 0}' input.txt)
  tsfinish=$(awk 'NR==3 {print $2 + 0}' input.txt)
  now=$(date -u +%s)
  echo "$(date -u +'%F %T UTC')   log: $log"
  if pgrep -x sn3d > /dev/null; then echo "sn3d: running on this machine ($(pgrep -cx sn3d) processes)"
  else echo "sn3d: NOT running on this machine (finished, stopped, or it runs on another machine/container)"; fi
  awk -v now="$now" -v nts="$ntimesteps" -v tsf="$tsfinish" '
    function secs(s,   y, m, d) {  # seconds since 1970 of a time like 2026-12-23T11:04:06Z, without the time functions that some awks lack
      y = substr(s, 1, 4) + 0; m = substr(s, 6, 2) + 0; d = substr(s, 9, 2) + 0
      if (m <= 2) { y--; m += 12 }
      return (365 * y + int(y / 4) - int(y / 100) + int(y / 400) + int((153 * (m - 3) + 2) / 5) + d - 719469) * 86400 + substr(s, 12, 2) * 3600 + substr(s, 15, 2) * 60 + substr(s, 18, 2)
    }
    /timestep [0-9]+: time before update grid/ { ts = $3 + 0; sub(":", "", ts); tstart[ts] = secs($1); cur = ts; phase = "grid update";
        if (match($0, /ts_mid [0-9.]+/)) tmid[ts] = substr($0, RSTART + 7, RLENGTH - 7); cells = 0 }
    /calculating cooling_rates for timestep [0-9]+ cell/ { cells++ }
    /assigned [0-9]+ modelgrid cells/ { for (i = 1; i <= NF; i++) if ($i == "assigned") ncell = $(i + 1) }
    /time after update grid on all processes/ { phase = "packet propagation"; tgrid[cur] = secs($1) }
    /time after update packets for all processes/ { phase = "end of timestep (writing files)"; tend[cur] = secs($1); done = cur; ndone++ ; sumdt += tend[cur] - tstart[cur]; lastdt = tend[cur] - tstart[cur] }
    /sn3d finished/ { finished = 1 }
    { last = $1 }
    END {
      if (cur == "") { print "still in the setup (reading the atomic data), no timestep yet"; exit }
      if (finished) { printf "FINISHED: timesteps up to %d of 0..%d are done (simulated time %s d)\n", done, nts - 1, tmid[done]; exit }
      printf "timestep %d of 0..%d (this job stops after %d), simulated time %s d\n", cur, nts - 1, tsf - 1, tmid[cur]
      if (phase == "grid update" && ncell > 0) printf "phase: grid update, cell %d of %d on rank 0\n", cells, ncell
      else printf "phase: %s, for %d s\n", phase, now - (phase == "packet propagation" ? tgrid[cur] : tend[cur])
      ago = now - secs(last); if (ago < 0) ago = 0
      printf "in this timestep for %d s; last log line %d s ago\n", now - tstart[cur], ago
      if (ndone > 0) {
        avg = sumdt / ndone; left = (tsf - cur) * avg - (now - tstart[cur]); if (left < 0) left = 0
        printf "time per timestep: last %d s, mean of %d in this job %d s\n", lastdt, ndone, avg
        printf "estimated time left: %.1f h\nENDEPOCH %d\n", left / 3600, now + left
      }
    }' "$log" | while IFS= read -r line; do
      if [[ "$line" == ENDEPOCH* ]]; then echo "expected end: $(date -u -d "@${line#ENDEPOCH }" +'%F %H:%M UTC')"; else echo "$line"; fi
    done
  local err
  err=$(grep -hE 'MPI_ABORT|abort|\[error\]|fatal' sn3d_stdout*.log 2>/dev/null | tail -2)
  [[ -n "$err" ]] && echo "possible error in sn3d_stdout*.log (may be from an older run): $err"
}
if [[ $watch == 1 ]]; then while true; do clear; report; sleep 30; done; else report; fi
