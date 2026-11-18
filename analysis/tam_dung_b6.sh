#!/usr/bin/env bash
# Tạm dừng B6 ở RANH GIỚI LƯỢT (yêu cầu của nhóm 08/11 ~23:15, để chạy tiếp hôm sau). Chạy TRONG container hospital_nav:
#   docker exec -w /home/kha/hospital_delivery_robot hospital_nav bash analysis/tam_dung_b6.sh
# 1) giết các vòng điều khiển chay_b6.sh / run_map_b6.sh (để không tự khởi động lại ngăn);
# 2) mỗi ngăn: chờ runs.csv có thêm MỘT dòng (lượt đang chạy đã xong và đã ghi, run_step_b6.py flush từng dòng), rồi giết
#    runner và chồng Gazebo + Nav2 của ĐÚNG domain/cổng đó (lọc /proc/<pid>/environ, như stop_stack trong run_map_b6.sh);
# 3) dừng bộ ghi RTF.
# Không lượt nào bị cắt giữa chừng được ghi. Nếu quá 20 phút một ngăn chưa xong lượt (hoặc runner đã tự dừng) thì vẫn dừng:
# lượt dở KHÔNG được ghi và sẽ chạy lại từ đầu khi tiếp tục (như khi runner dừng sớm trong giao thức).
# Chạy tiếp: analysis/tiep_tuc_b6.sh (trên máy chủ).
cd /home/kha/hospital_delivery_robot
REC=step_b/results_b6/tam_dung_b6.log
echo "== $(date '+%F %T') bắt đầu tạm dừng B6" | tee -a $REC
pkill -9 -f '[c]hay_b6.sh'
pkill -9 -f '[r]un_map_b6.sh'
sleep 1

stop_one() {      # $1 domain  $2 cổng  $3 thư mục kết quả
  local D=$1 PORT=$2 OUT=$3
  mine() { tr '\0' '\n' < /proc/$1/environ 2>/dev/null | grep -qx -e "GAZEBO_MASTER_URI=http://localhost:$PORT" -e "ROS_DOMAIN_ID=$D"; }
  runner_alive() { for p in $(pgrep -f '[r]un_step_b6.py'); do mine $p && return 0; done; return 1; }
  local c0=$(( $(wc -l < $OUT/runs.csv) - 1 )) t0=$(date +%s) how='ranh giới lượt'
  while [ $(( $(wc -l < $OUT/runs.csv) - 1 )) -le $c0 ]; do
    runner_alive || { how='runner đã dừng trước'; break; }
    [ $(( $(date +%s) - t0 )) -gt 1200 ] && { how='quá 20 phút, lượt dở bỏ (chưa ghi)'; break; }
    sleep 1
  done
  for p in $(pgrep -f '[r]un_step_b6.py'); do mine $p && kill -9 $p; done
  for p in $(pgrep -f '[s]tep_b6.launch.py'); do mine $p && kill -INT $p; done
  sleep 5
  for p in $(pgrep -x gzserver) $(pgrep -x gzclient) $(pgrep -f 'nav2_[a-z_]*/') $(pgrep -f '[r]obot_state_publisher'); do
    mine $p && kill -9 $p 2>/dev/null
  done
  local n=$(( $(wc -l < $OUT/runs.csv) - 1 ))
  local last=$(tail -1 $OUT/runs.csv | cut -d, -f1,2)
  echo "== $(date '+%F %T') TẠM DỪNG (dừng tay theo yêu cầu, $how): $n/250 lượt đã ghi, lượt cuối $last; chạy tiếp bằng tiep_tuc_b6.sh" >> $OUT/run_map.log
  echo "$(date '+%F %T') $OUT domain $D cổng $PORT: $n/250 lượt đã ghi (lượt cuối pair,planner = $last); $how" | tee -a $REC
}

stop_one 64 11360 step_b/results_b6/partA &
stop_one 65 11361 step_b/results_b6/partB &
stop_one 66 11362 map2_clinic/results_b6/partA &
stop_one 67 11363 map2_clinic/results_b6/partB &
stop_one 68 11364 map3_hospital/results_b6/partA &
stop_one 69 11365 map3_hospital/results_b6/partB &
wait
pkill -f '[g]hi_rtf.sh'
left=0
for p in $(pgrep -x gzserver) $(pgrep -f '[r]un_step_b6.py') $(pgrep -f 'nav2_[a-z_]*/'); do
  tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -qE '^ROS_DOMAIN_ID=(6[4-9])$' && left=$((left+1))
done
echo "== $(date '+%F %T') xong tạm dừng; tiến trình B6 còn sót (domain 64–69): $left" | tee -a $REC
