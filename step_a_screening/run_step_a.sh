#!/usr/bin/env bash
# Chạy toàn bộ Bước A trên maps/hospital.yaml (trong container hospital_nav):
#   sinh cặp -> Nav2 (8 ứng viên + Dijkstra) -> Geodesic -> chỉ số -> đặc điểm cặp -> Pareto -> thống kê.
#   ./run_step_a.sh                  # 200 cặp chính thức, seed 2026 -> results/
#   ./run_step_a.sh --pilot          # 50 cặp chạy thử, seed riêng -> results_pilot/
#   ./run_step_a.sh --scenarios ../map2_clinic/config/scenarios.yaml --results ../map2_clinic/results_stepA
#                                    # bản đồ khác: bản đồ lấy từ base_map của file kịch bản
# Cần: nav2_ws đã build (colcon build trong ../nav2_ws). Nav2 được bật và tắt trong script.
set -eo pipefail
cd "$(dirname "$0")"
source /opt/ros/humble/setup.bash
source ../nav2_ws/install/setup.bash

PILOT=()
RESULTS=results
SCEN=config/scenarios.yaml
while [ $# -gt 0 ]; do
  case "$1" in
    --pilot) PILOT=(--pilot); RESULTS=results_pilot ;;
    --scenarios) SCEN="$2"; shift ;;
    --results) RESULTS="$2"; shift ;;
    *) echo "Tham số lạ: $1"; exit 1 ;;
  esac
  shift
done
MAP=$(python3 -c "import yaml, os; print(os.path.abspath(yaml.safe_load(open('$SCEN'))['base_map']))")
S=(--scenarios "$SCEN")

python3 scripts/gen_pairs.py "${PILOT[@]}" "${S[@]}" --results "$RESULTS"
ros2 launch launch/step_a.launch.py map:="$MAP" > /tmp/step_a_launch.log 2>&1 &
LAUNCH=$!
trap 'kill -INT $LAUNCH 2>/dev/null; sleep 3; pkill -P $LAUNCH 2>/dev/null || true' EXIT
sleep 12
python3 scripts/run_planners.py "${S[@]}" --results "$RESULTS"
python3 scripts/fm2_planner.py "${S[@]}" --results "$RESULTS" --planners Geodesic
python3 scripts/metrics.py "${S[@]}" --results "$RESULTS"
python3 scripts/pair_features.py "${S[@]}" --results "$RESULTS"
python3 scripts/pareto.py "${S[@]}" --results "$RESULTS"
python3 scripts/pareto.py "${S[@]}" --results "$RESULTS" --clearance d_min
python3 scripts/step_a_stats.py "${S[@]}" --results "$RESULTS"
echo "Xong: $RESULTS/pareto_summary.md, $RESULTS/step_a_stats.md"
