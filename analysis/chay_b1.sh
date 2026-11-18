#!/usr/bin/env bash
# B1 (step_b/PREREG_B1.md): một ngăn chạy nối tiếp nhiều phần (mức:phần), giao thức lập một lần như lượt chính.
#   chay_b1.sh <domain> <cổng> <mức:phần> [<mức:phần> ...]     vd. chay_b1.sh 64 11360 0:a 1:a 2:a
H=/home/kha/hospital_delivery_robot; cd $H
M2=$H/map2_clinic; M3=$H/map3_hospital
DOM=$1; PORT=$2; shift 2
for spec in "$@"; do
  K=${spec%%:*}; P=${spec#*:}
  step_b/run_map.sh --domain $DOM --port $PORT --world $M3/b1/L$K.world \
    --model-path $H/third_party/aws-robomaker-hospital-world/fuel_models:$M2/world/fuel_models:/usr/share/gazebo-11/models \
    --map $M3/b1/L$K.yaml --map-loc $M3/b1/L${K}_loc.yaml --spawn 39.88 15.53 \
    --params $H/step_b/config/nav2_step_b_b2.yaml --planners "AStar ThetaStar FM2 Voronoi FM2_s250" \
    --pairs $M3/results_b1/L$K/part$P/pairs_H.csv --results map3_hospital/results_b1/L$K/part$P
  sleep 20
done
