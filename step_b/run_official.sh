#!/usr/bin/env bash
# Chạy Bước B chính thức không cần trông (trong container hospital_nav):
#   - bật Gazebo + Nav2 (step_b.launch.py) nếu chưa chạy;
#   - chạy run_step_b.py trên 200 cặp chính thức × 4 planner; chạy tiếp lượt dở nếu bị ngắt;
#   - nếu Gazebo/Nav2 chết: tắt sạch, chờ cổng 11345 nhả, bật lại.
#   ./step_b/run_official.sh            (log: /tmp/step_b_official.log)
cd "$(dirname "$0")/.."
source /opt/ros/humble/setup.bash
source nav2_ws/install/setup.bash
source /usr/share/gazebo/setup.sh
PAIRS=step_a_screening/results/pairs_H.csv
OUT=step_b/results
TOTAL=$(( ($(wc -l < "$PAIRS") - 1) * 4 ))

start_stack() {
  for p in $(pgrep -f '[s]tep_b.launch.py'); do kill -INT "$p"; done; sleep 5
  for p in $(pgrep -x gzserver) $(pgrep -f 'nav2_[a-z_]*/' ) $(pgrep -f 'robot_state_publisher'); do kill -9 "$p" 2>/dev/null; done
  for i in $(seq 1 60); do ss -ltn 2>/dev/null | grep -q ':11345 ' || break; sleep 1; done
  nohup ros2 launch step_b/launch/step_b.launch.py > /tmp/step_b.log 2>&1 &
  sleep 40
}

done_runs() { [ -f "$OUT/runs.csv" ] && echo $(( $(wc -l < "$OUT/runs.csv") - 1 )) || echo 0; }

start_stack                       # luôn khởi động lại: nạp đúng bản đồ hiện tại (v2.1)
for attempt in $(seq 1 30); do
  [ "$(done_runs)" -ge "$TOTAL" ] && break
  echo "== $(date '+%F %T') lần chạy $attempt, đã xong $(done_runs)/$TOTAL"
  python3 -u step_b/scripts/run_step_b.py --pairs "$PAIRS" --results "$OUT"
  [ "$(done_runs)" -ge "$TOTAL" ] && break
  echo "== $(date '+%F %T') runner dừng sớm; khởi động lại Gazebo + Nav2"
  start_stack
done
echo "== $(date '+%F %T') KẾT THÚC: $(done_runs)/$TOTAL lượt"
