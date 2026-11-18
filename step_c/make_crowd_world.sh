#!/usr/bin/env bash
# Bước C: sinh world có người đi bộ HuNavSim + plugin va chạm cho người (actor_collider).
#   step_c/make_crowd_world.sh <tên> <world gốc> <agents.yaml> "<mô hình bỏ qua, cách nhau dấu cách>" [update_rate=10]
# Ra: step_c/worlds/<tên>/crowd.world. Cần hunav_ws và nav2_ws (actor_collider) đã build.
P=/home/kha/hospital_delivery_robot
source /opt/ros/humble/setup.bash; source $P/hunav_ws/install/setup.bash
NAME=$1; BASE=$2; AG=$3; IGN=$4; RATE=${5:-10.0}
export ROS_DOMAIN_ID=${GEN_DOMAIN:-60}
D=$P/step_c/worlds/$NAME; mkdir -p $D; cp $BASE $D/base.world; rm -f $D/generatedWorld.world
cp $AG $D/agents.yaml; echo "$IGN" > $D/ignore.txt; echo "$RATE" > $D/update_rate.txt   # run_map.sh --crowd đọc lại
setsid ros2 run hunav_agent_manager hunav_loader --ros-args --params-file $AG > $D/gen.log 2>&1 &
LOADER=$!; sleep 3
timeout 20 ros2 run hunav_gazebo_wrapper hunav_gazebo_world_generator --ros-args -p base_world:=$D/base.world \
  -p use_gazebo_obs:=true -p update_rate:=$RATE -p robot_name:=hospital_robot -p global_frame_to_publish:=map \
  -p use_navgoal_to_start:=false -p navgoal_topic:=goal_pose -p "ignore_models:=\"$IGN\"" >> $D/gen.log 2>&1
kill -- -$LOADER 2>/dev/null; wait $LOADER 2>/dev/null   # cả nhóm tiến trình (ros2 run + nút con)
python3 - "$D" <<'PY'
import sys
d = sys.argv[1]
s = open(f'{d}/generatedWorld.world').read()
i = s.index('>', s.index('<world')) + 1
s = s[:i] + ('\n    <plugin name="actor_collider" filename="libActorCollider.so"><radius>0.25</radius>'
             '<height>1.7</height><rate>100</rate><lift>0.05</lift><static>true</static></plugin>') + s[i:]
open(f'{d}/crowd.world', 'w').write(s)
print(f'{s.count("<actor")} người -> {d}/crowd.world')
PY
