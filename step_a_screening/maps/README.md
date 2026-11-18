# Bản đồ

| File | Nội dung |
|---|---|
| `hospital.yaml/.pgm` | **Bản đồ thí nghiệm = v2** (bản sao của `hospital_v2.*`): vật cản trong dải cao 0,03–1,17 m |
| `hospital_loc.yaml/.pgm` | Bản đồ định vị (AMCL, Bước B): lát cắt ở độ cao quét của robot thật, 0,355 m |
| `hospital_v2_raw.*`, `hospital_loc_raw.*` | Trước khi làm sạch; `hospital_v2_raw.counts.npz`: số tia chạm, độ cao chạm thấp nhất mỗi ô, điểm lưới |
| `hospital_v1.*` | Bản đồ v1 (lát cắt LiDAR TurtleBot3 ở 0,13 m), dùng cho `results_v1/` và chạy thử |
| `hospital_v1_v2_diff.png` | Vật cản v2 thêm so với v1, tô theo độ cao chạm thấp nhất |
| `hospital_raw.*` | Bản quét SLAM lái tay (chỉ dùng để đặt lưới điểm) |
| `test_hospital*` | Bản đồ giả lập để chạy thử script, **không dùng cho bài báo** |

## Tạo bản đồ v2 (trong container, từ `~/hospital_delivery_robot`)

```
ros2 launch robot_model/launch/hospital_sim.launch.py gui:=false rviz:=false robot:=false    # chỉ world
cd step_a_screening
python3 -u scripts/auto_map3d.py               # ~50 phút: maps/hospital_v2_raw.*, maps/hospital_loc_raw.*
python3 scripts/clean_map.py --raw maps/hospital_v2_raw.yaml --out maps/hospital_v2.yaml
python3 scripts/clean_map.py --raw maps/hospital_loc_raw.yaml --out maps/hospital_loc.yaml
cp maps/hospital_v2.pgm maps/hospital.pgm; sed 's/hospital_v2.pgm/hospital.pgm/' maps/hospital_v2.yaml > maps/hospital.yaml
```
Cách làm và lý do: docstring của `scripts/auto_map3d.py`. Hai lưu ý đã gặp:
- Khởi động lại Gazebo phải chờ cổng 11345 được nhả; launch bị `timeout` giết thì Gazebo còn chạy nhưng không phát
  `/clock`, khi đó mọi kiểm tra dấu thời gian đều sai.
- Cảm biến 3D nặng nên Gazebo trả dữ liệu của vị trí cũ; script chỉ nhận đám điểm khớp LiDAR kiểm chứng.

## Bản đồ v1 (lịch sử)


1. `docker/setup_hospital_world.sh`: clone nhánh ros2 ở commit 7161eb8 vào `third_party/`, tải ~40 mô hình
   nội thất từ Gazebo Fuel và đóng gói lưu lại. Giữ nguyên nội thất (kể cả 22 mô hình người tĩnh).
2. Bản quét gợi ý `hospital_raw.*` (SLAM Toolbox, lái tay bằng `scripts/teleop_hold.py`): chỉ dùng để đặt lưới
   điểm cho bước 3. Bản này có vật cản ảo do robot chúi khi tăng/giảm tốc (tia LiDAR chạm sàn) nên
   **không dùng trực tiếp**.
3. Bản đồ dùng cho thí nghiệm, tạo tự động ở vị trí biết chính xác (không SLAM, không lái tay):
   ```
   ros2 launch launch/mapping.launch.py gui:=false rviz:=false slam:=false
   python3 scripts/auto_map.py            # lưới 1 m trên vùng trống của hospital_raw -> hospital_auto_raw.*
   python3 scripts/clean_map.py --raw maps/hospital_auto_raw.yaml   # -> hospital.yaml
   ```
   Robot được dịch chuyển tới từng điểm, đứng yên, thẳng (bỏ lần quét nếu nghiêng > 0.02 rad), pose lấy từ
   /odom (pose thật trong khung world của Gazebo). Bản đồ nằm trong khung world của Gazebo.
4. `clean_map.py`: ô chưa biết -> vật cản, trừ đốm chưa biết nhỏ (<= 20 ô) không chạm vật cản -> trống.
   Lý do: `map_saver_cli` ghi ô chưa biết màu 205 với `free_thresh: 0.25`, khi nạp lại Nav2 hiểu là TRỐNG.

| File | Nội dung |
|---|---|
| `hospital.yaml/.pgm` | bản đồ thí nghiệm (chỉ trống/vật cản) |
| `hospital_auto_raw.*` | bản đồ tự động trước khi làm sạch; `.counts.npz`: số lượt chạm/xuyên mỗi ô và các điểm lưới |
| `hospital_raw.*` | bản quét SLAM lái tay (gợi ý); `hospital_posegraph.*` để quét bổ sung |
| `hospital_backup_flip*.yaml` | bản lưu dự phòng lúc robot bị lật khi quét tay |

Nếu AWS Hospital World không chạy được trên Humble: dùng Open-RMF clinic hoặc dựng bản đồ từ mặt bằng bằng Arena.
