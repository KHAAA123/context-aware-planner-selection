#!/usr/bin/env bash
# B5 (step_b/PREREG_B5.md): chạy lại y hệt lượt chính (lập một lần, 4 planner chuẩn) cho 30 cặp đầu seed 2030.
#   chay_b5.sh <bản đồ 1|2|3> <lần 2|3> <domain> <cổng>
H=/home/kha/hospital_delivery_robot; cd $H
M=$1; R=$2; DOM=$3; PORT=$4
M2=$H/map2_clinic; M3=$H/map3_hospital
case $M in
  1) D=step_b; ARGS="--map $H/step_a_screening/maps/hospital.yaml --map-loc $H/step_a_screening/maps/hospital_loc.yaml --spawn 0.0 11.9";;
  2) D=map2_clinic; ARGS="--world $M2/world/clinic_L1.world --model-path $M2/world/models:$M2/world/fuel_models:/usr/share/gazebo-11/models --map $M2/maps/clinic.yaml --map-loc $M2/maps/clinic_loc.yaml --spawn 31.12 -19.12";;
  3) D=map3_hospital; ARGS="--world $M3/world/hospital3.world --model-path $H/third_party/aws-robomaker-hospital-world/fuel_models:$M2/world/fuel_models:/usr/share/gazebo-11/models --map $M3/maps/hospital3.yaml --map-loc $M3/maps/hospital3_loc.yaml --spawn 39.88 15.53";;
esac
step_b/run_map.sh --domain $DOM --port $PORT $ARGS --pairs $H/$D/results_b5/rep$R/pairs_H.csv --results $D/results_b5/rep$R
