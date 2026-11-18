#!/usr/bin/env bash
# Ghi RTF (gz stats) của các ngăn Gazebo mỗi 60 s: ghi_rtf.sh <tệp csv> <cổng...>; dừng khi không còn gzserver nào trên các cổng.
source /usr/share/gazebo/setup.sh
OUT=$1; shift
[ -f "$OUT" ] || echo "time_utc,port,rtf" > "$OUT"
while true; do
  alive=0
  for p in "$@"; do
    r=$(GAZEBO_MASTER_URI=http://localhost:$p timeout 5 gz stats -p 2>/dev/null | tail -1 | cut -d, -f1 | tr -d ' ')
    if [ -n "$r" ]; then alive=1; echo "$(date -u '+%F %T'),$p,$r" >> "$OUT"; fi
  done
  [ $alive -eq 0 ] && sleep 300 && continue
  sleep 60
done
