#!/bin/bash
# usage: guarded.sh <log> <limit_MB> cmd...   runs cmd, samples its memory (top "MEM", includes compressed/GPU-shared pages),
# kills it by its own PID if it passes the limit, and appends the peak to <log>.mem
LOG=$1; LIM=$2; shift 2
"$@" > "$LOG" 2>&1 &
PID=$!
PEAK=0
while kill -0 $PID 2>/dev/null; do
  M=$(top -l 1 -pid $PID -stats pid,mem 2>/dev/null | tail -1 | awk '{print $2}')
  case "$M" in *G) V=$(echo "${M%G}*1024/1" | bc);; *M) V=${M%M};; *K) V=0;; *) V=0;; esac
  V=${V%%.*}; [ -z "$V" ] && V=0
  [ "$V" -gt "$PEAK" ] && PEAK=$V
  if [ "$V" -gt "$LIM" ]; then echo "GUARD: killing PID $PID at ${V} MB > ${LIM} MB" >> "$LOG.mem"; kill $PID; break; fi
  sleep 3
done
wait $PID 2>/dev/null
echo "peak_MB $PEAK (pid $PID, limit $LIM)" >> "$LOG.mem"
