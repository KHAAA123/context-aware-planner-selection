#!/usr/bin/env bash
# Hướng C (step_b/PREREG_C.md): một ngăn = một bản đồ × một cấu hình (c1 | c2), 50 cặp seed 2030 đầu, 4 planner chuẩn,
# giao thức lập một lần như seed 2030 (K0); chỉ đổi tệp tham số Nav2.
#   chay_c.sh <bản đồ 1|2|3> <c1|c2> <domain> <cổng> [thư mục kết quả, mặc định <D>/results_<cfg>/partA]
H=/home/kha/hospital_delivery_robot; cd $H
M=$1; CFG=$2; DOM=$3; PORT=$4
M2=$H/map2_clinic; M3=$H/map3_hospital
case $M in
  1) D=step_b; ARGS="--map $H/step_a_screening/maps/hospital.yaml --map-loc $H/step_a_screening/maps/hospital_loc.yaml --spawn 0.0 11.9";;
  2) D=map2_clinic; ARGS="--world $M2/world/clinic_L1.world --model-path $M2/world/models:$M2/world/fuel_models:/usr/share/gazebo-11/models --map $M2/maps/clinic.yaml --map-loc $M2/maps/clinic_loc.yaml --spawn 31.12 -19.12";;
  3) D=map3_hospital; ARGS="--world $M3/world/hospital3.world --model-path $H/third_party/aws-robomaker-hospital-world/fuel_models:$M2/world/fuel_models:/usr/share/gazebo-11/models --map $M3/maps/hospital3.yaml --map-loc $M3/maps/hospital3_loc.yaml --spawn 39.88 15.53";;
esac
case $DOM in 64|65|66|67|68|69|70) ;; *) echo "domain $DOM không được phép (chỉ 64–70)"; exit 1;; esac
OUT=${5:-$D/results_$CFG/partA}
step_b/run_map.sh --domain $DOM --port $PORT $ARGS --params $H/step_b/config/nav2_step_c_$CFG.yaml \
  --pairs $H/$OUT/pairs_H.csv --results $OUT
