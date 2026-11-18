#!/usr/bin/env bash
# B6 (PREREG_B6.md): bản sao của run_map.sh, chỉ đổi launch (step_b6.launch.py, thêm bt_navigator + behavior_server) và runner (run_step_b6.py).
# Chạy Bước B trên một bản đồ bất kỳ, không cần trông (trong container hospital_nav), như run_official.sh nhưng:
#   - Gazebo + Nav2 ở ROS domain / cổng Gazebo riêng -> nhiều thí nghiệm chạy song song không đụng nhau;
#   - khi khởi động lại chỉ giết tiến trình của CHÍNH domain/cổng đó (đọc biến môi trường trong /proc/<pid>/environ).
#   step_b/run_map.sh --domain 44 --port 11346 --world W.world --model-path P1:P2 --map M.yaml --map-loc L.yaml \
#       --spawn X Y --pairs pairs.csv --results DIR [--planners "AStar ThetaStar FM2 Voronoi"]
# Log: <results>/run_map.log. Chạy tiếp lượt dở nếu bị ngắt (run_step_b.py bỏ qua lượt đã có trong runs.csv).
cd "$(dirname "$0")/.."
source /opt/ros/humble/setup.bash
source nav2_ws/install/setup.bash
source /usr/share/gazebo/setup.sh
PLANNERS="AStar ThetaStar FM2 Voronoi"
while [ $# -gt 0 ]; do
  case "$1" in
    --domain) DOMAIN="$2"; shift ;;
    --port) PORT="$2"; shift ;;
    --world) WORLD="$2"; shift ;;
    --model-path) MODEL_PATH="$2"; shift ;;
    --map) MAP="$2"; shift ;;
    --map-loc) MAP_LOC="$2"; shift ;;
    --spawn) SX="$2"; SY="$3"; shift 2 ;;
    --pairs) PAIRS="$2"; shift ;;
    --results) OUT="$2"; shift ;;
    --planners) PLANNERS="$2"; shift ;;
    --params) PARAMS="$2"; shift ;;
    --crowd) CROWD="$2"; shift ;;          # Bước C: thư mục step_c/worlds/<tên> (make_crowd_world.sh)
    --runner-args) RUNNER_ARGS="$2"; shift ;;
    *) echo "Tham số lạ: $1"; exit 1 ;;
  esac
  shift
done
export ROS_DOMAIN_ID=$DOMAIN GAZEBO_MASTER_URI=http://localhost:$PORT
if [ -n "$CROWD" ]; then                    # người đi bộ HuNavSim: world có actor + plugin, nút quản lý người cùng domain
  source $PWD/hunav_ws/install/setup.bash
  HUNAV_MODELS=$PWD/hunav_ws/install/hunav_gazebo_wrapper/share/hunav_gazebo_wrapper/models
  WORLD=$CROWD/crowd.world
  MODEL_PATH=${MODEL_PATH:+$MODEL_PATH:}$HUNAV_MODELS
  export GAZEBO_RESOURCE_PATH=/usr/share/gazebo-11:$HUNAV_MODELS
  export GAZEBO_PLUGIN_PATH=$PWD/hunav_ws/install/hunav_gazebo_wrapper/lib:$PWD/nav2_ws/install/actor_collider/lib:/usr/lib/x86_64-linux-gnu/gazebo-11/plugins${GAZEBO_PLUGIN_PATH:+:$GAZEBO_PLUGIN_PATH}
fi
mkdir -p "$OUT"
LOG="$OUT/run_map.log"
N_PL=$(echo $PLANNERS | wc -w)
TOTAL=$(( ($(wc -l < "$PAIRS") - 1) * N_PL ))

mine() {   # pid thuộc thí nghiệm này: cùng cổng Gazebo hoặc cùng ROS domain
  tr '\0' '\n' < /proc/$1/environ 2>/dev/null | grep -qx -e "GAZEBO_MASTER_URI=http://localhost:$PORT" -e "ROS_DOMAIN_ID=$DOMAIN"
}

stop_stack() {     # chỉ tiến trình của domain/cổng này
  for p in $(pgrep -f '[s]tep_b6.launch.py'); do mine $p && kill -INT $p; done; sleep 5
  for p in $(pgrep -x gzserver) $(pgrep -x gzclient) $(pgrep -f 'nav2_[a-z_]*/') $(pgrep -f '[r]obot_state_publisher') \
           $(pgrep -f '[h]unav_'); do
    mine $p && kill -9 $p 2>/dev/null
  done
}

start_stack() {
  stop_stack
  for i in $(seq 1 60); do ss -ltn 2>/dev/null | grep -q ":$PORT " || break; sleep 1; done
  local extra=()     # world / model_path trống -> bỏ hẳn tham số (ros2 launch không nhận giá trị rỗng): mặc định AWS
  [ -n "$WORLD" ] && extra+=(world:="$WORLD")
  [ -n "$MODEL_PATH" ] && extra+=(model_path:="$MODEL_PATH")
  [ -n "$PARAMS" ] && extra+=(params:="$PARAMS")     # G4: bộ điều khiển khác
  if [ -n "$CROWD" ]; then                  # bộ nạp + bộ sinh world (phục vụ /get_agents) + bộ quản lý người
    nohup ros2 run hunav_agent_manager hunav_loader --ros-args --params-file $CROWD/agents.yaml > "$OUT/hunav.log" 2>&1 &
    sleep 3
    nohup ros2 run hunav_gazebo_wrapper hunav_gazebo_world_generator --ros-args -p base_world:=$CROWD/base.world \
      -p use_gazebo_obs:=true -p update_rate:=$(cat $CROWD/update_rate.txt) -p robot_name:=hospital_robot \
      -p global_frame_to_publish:=map -p use_navgoal_to_start:=false -p navgoal_topic:=goal_pose \
      -p "ignore_models:=\"$(cat $CROWD/ignore.txt)\"" >> "$OUT/hunav.log" 2>&1 &
    sleep 3
    nohup ros2 run hunav_agent_manager hunav_agent_manager >> "$OUT/hunav.log" 2>&1 &
  fi
  nohup ros2 launch step_b/launch/step_b6.launch.py "${extra[@]}" map:="$MAP" map_loc:="$MAP_LOC" x:="$SX" y:="$SY" \
      > "$OUT/stack.log" 2>&1 &
  sleep 40
}

done_runs() { [ -f "$OUT/runs.csv" ] && echo $(( $(wc -l < "$OUT/runs.csv") - 1 )) || echo 0; }

{
  echo "== $(date '+%F %T') domain $DOMAIN, cổng $PORT, world $WORLD, map $MAP, cặp $PAIRS, $TOTAL lượt"
  start_stack
  for attempt in $(seq 1 30); do
    [ "$(done_runs)" -ge "$TOTAL" ] && break
    echo "== $(date '+%F %T') lần chạy $attempt, đã xong $(done_runs)/$TOTAL"
    python3 -u step_b/scripts/run_step_b6.py --pairs "$PAIRS" --results "$OUT" --planners $PLANNERS $RUNNER_ARGS
    [ "$(done_runs)" -ge "$TOTAL" ] && break
    echo "== $(date '+%F %T') runner dừng sớm; khởi động lại Gazebo + Nav2"
    start_stack
  done
  echo "== $(date '+%F %T') KẾT THÚC: $(done_runs)/$TOTAL lượt"
  stop_stack       # INT cho launch không tắt được gzserver (đã thấy 22/10): giết luôn theo domain/cổng
} >> "$LOG" 2>&1
