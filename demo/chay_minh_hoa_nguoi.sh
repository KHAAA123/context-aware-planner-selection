#!/usr/bin/env bash
# MINH HOẠ (không phải thí nghiệm của bài): một cặp ngẫu nhiên của thí nghiệm người đi bộ (bản đồ 1, HuNavSim, step_c/worlds/map1),
# cấu hình Nav2/RPP mặc định của launch như bài, có cửa sổ Gazebo + RViz để xem. Domain 70, cổng 11370; kết quả ghi vào thư mục minh hoạ.
#   minh_hoa/chay_minh_hoa_nguoi.sh <thư mục ra> "<planner…>"        (chạy trong container hospital_nav)
H=/home/kha/hospital_delivery_robot; cd $H
OUT=$1; PLANNERS=${2:-"FM2 Voronoi"}
DOMAIN=70; PORT=11370
source /opt/ros/humble/setup.bash; source nav2_ws/install/setup.bash; source /usr/share/gazebo/setup.sh
source $H/hunav_ws/install/setup.bash
export ROS_DOMAIN_ID=$DOMAIN GAZEBO_MASTER_URI=http://localhost:$PORT ROS_LOCALHOST_ONLY=1
CROWD=$H/step_c/worlds/map1
HUNAV_MODELS=$H/hunav_ws/install/hunav_gazebo_wrapper/share/hunav_gazebo_wrapper/models
export GAZEBO_RESOURCE_PATH=/usr/share/gazebo-11:$HUNAV_MODELS
export GAZEBO_PLUGIN_PATH=$H/hunav_ws/install/hunav_gazebo_wrapper/lib:$H/nav2_ws/install/actor_collider/lib:/usr/lib/x86_64-linux-gnu/gazebo-11/plugins
mkdir -p $OUT
# như run_map.sh --crowd (bản đồ 1): bộ nạp người, bộ sinh world, bộ quản lý người
nohup ros2 run hunav_agent_manager hunav_loader --ros-args --params-file $CROWD/agents.yaml > $OUT/hunav.log 2>&1 &
sleep 3
nohup ros2 run hunav_gazebo_wrapper hunav_gazebo_world_generator --ros-args -p base_world:=$CROWD/base.world \
  -p use_gazebo_obs:=true -p update_rate:=$(cat $CROWD/update_rate.txt) -p robot_name:=hospital_robot \
  -p global_frame_to_publish:=map -p use_navgoal_to_start:=false -p navgoal_topic:=goal_pose \
  -p "ignore_models:=\"$(cat $CROWD/ignore.txt)\"" >> $OUT/hunav.log 2>&1 &
sleep 3
nohup ros2 run hunav_agent_manager hunav_agent_manager >> $OUT/hunav.log 2>&1 &
nohup ros2 launch step_b/launch/step_b.launch.py gui:=true rviz:=true world:=$CROWD/crowd.world model_path:=$HUNAV_MODELS:/usr/share/gazebo-11/models:$H/third_party/aws-robomaker-hospital-world/models:$H/third_party/aws-robomaker-hospital-world/fuel_models \
  map:=$H/step_a_screening/maps/hospital.yaml map_loc:=$H/step_a_screening/maps/hospital_loc.yaml x:=0.0 y:=11.9 \
  > $OUT/stack.log 2>&1 &
sleep 45
python3 -u step_b/scripts/run_step_b.py --pairs $OUT/pairs_H.csv --results $OUT --planners $PLANNERS --people --replan 2 \
  > $OUT/runner.log 2>&1
echo "XONG MINH HOA $(date '+%F %T')" >> $OUT/runner.log
