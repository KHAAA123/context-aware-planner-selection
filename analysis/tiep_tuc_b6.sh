#!/usr/bin/env bash
# Chạy tiếp B6 sau tam_dung_b6.sh: khởi lại ĐÚNG 6 ngăn như lần đầu 08/11 13:34 (cùng chay_b6.sh, domain 64–69, cổng
# 11360–11365, cách nhau 2 s) và bộ ghi RTF. run_step_b6.py bỏ qua các lượt đã có trong runs.csv nên chỉ chạy phần còn lại;
# mã, tham số, cặp không đổi. Chạy trên máy chủ (host):  bash analysis/tiep_tuc_b6.sh
H=/home/kha/hospital_delivery_robot
docker start hospital_nav > /dev/null
left=$(docker exec hospital_nav bash -c 'n=0; for p in $(pgrep -x gzserver) $(pgrep -f "[r]un_step_b6.py") $(pgrep -f "[r]un_map_b6.sh"); do tr "\0" "\n" < /proc/$p/environ 2>/dev/null | grep -qE "^ROS_DOMAIN_ID=(6[4-9])$" && n=$((n+1)); done; pgrep -f "[r]un_map_b6.sh" > /dev/null && n=$((n+1)); echo $n')
[ "$left" -eq 0 ] || { echo "Còn tiến trình B6 đang chạy ($left) — không khởi lại"; exit 1; }
echo "== $(date '+%F %T') chạy tiếp B6" >> $H/step_b/results_b6/tam_dung_b6.log
for a in "1 A 64 11360" "1 B 65 11361" "2 A 66 11362" "2 B 67 11363" "3 A 68 11364" "3 B 69 11365"; do
  docker exec -d -w $H hospital_nav bash -c "nohup analysis/chay_b6.sh $a > /dev/null 2>&1"
  sleep 2
done
sleep 20
docker exec -d -w $H hospital_nav bash -c "nohup analysis/ghi_rtf.sh step_b/results_b6/rtf_log.csv 11360 11361 11362 11363 11364 11365 > /dev/null 2>&1"
echo "Đã khởi lại 6 ngăn B6 và bộ ghi RTF."
