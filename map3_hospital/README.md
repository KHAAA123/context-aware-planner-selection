# Bản đồ 3: bệnh viện tự dựng (tầng điều trị nội trú hai khoa, hành lang kép)

Dựng bằng mã, tái lập được (seed 2026). Căn cứ kích thước và bố cục: docstring của `scripts/build_world.py`.

| Tệp | Nội dung |
|---|---|
| `scripts/model_footprints.py` | hộp bao của mô hình đồ đạc (từ hình va chạm) -> `world/footprints.json` |
| `scripts/build_world.py` | sinh `world/hospital3.world`, vùng ngữ nghĩa `world/hospital3_rooms.json`, bản đồ gợi ý `maps/hospital3_seed.*`, mặt nạ sàn `maps/hospital3_floor.npz`, ảnh dự kiến `maps/hospital3_expected.png` |
| `launch/hospital3_world.launch.py` | Gazebo chỉ có world (để tạo bản đồ) |
| `config/scenarios.yaml` | cấu hình Bước A |
| `maps/hospital3.yaml` | **bản đồ thí nghiệm** (dải cao 0,03–1,17 m, đã làm sạch + mặt nạ sàn) |
| `maps/hospital3_loc.yaml` | bản đồ định vị (lát 0,355 m) cho AMCL ở Bước B |
| `results_stepA/`, `results_stepB/` | kết quả Bước A, Bước B |

Mô hình đồ đạc: `third_party/aws-robomaker-hospital-world/fuel_models` (trước) và `map2_clinic/world/fuel_models`.

## Tái lập (trong container `hospital_nav`, từ `~/hospital_delivery_robot`)

```
python3 map3_hospital/scripts/model_footprints.py
python3 map3_hospital/scripts/build_world.py
# tạo bản đồ: 2 Gazebo song song (mỗi Gazebo một nửa lưới điểm), LiDAR 3D 1 Hz (hình học tia như bản đồ 1, 2)
ROS_DOMAIN_ID=46 GAZEBO_MASTER_URI=http://localhost:11347 ros2 launch map3_hospital/launch/hospital3_world.launch.py &
ROS_DOMAIN_ID=47 GAZEBO_MASTER_URI=http://localhost:11348 ros2 launch map3_hospital/launch/hospital3_world.launch.py &
cd step_a_screening
ROS_DOMAIN_ID=46 GAZEBO_MASTER_URI=http://localhost:11347 python3 -u scripts/auto_map3d.py \
    --seed-map ../map3_hospital/maps/hospital3_seed.yaml --part 0/2 --rate-3d 1 \
    --out ../map3_hospital/maps/parts/p0_raw.yaml --out-loc ../map3_hospital/maps/parts/p0_loc_raw.yaml &
ROS_DOMAIN_ID=47 GAZEBO_MASTER_URI=http://localhost:11348 python3 -u scripts/auto_map3d.py \
    --seed-map ../map3_hospital/maps/hospital3_seed.yaml --part 1/2 --rate-3d 1 \
    --out ../map3_hospital/maps/parts/p1_raw.yaml --out-loc ../map3_hospital/maps/parts/p1_loc_raw.yaml
M=../map3_hospital/maps
python3 scripts/merge_counts.py --parts $M/parts/p0_raw.counts.npz $M/parts/p1_raw.counts.npz \
    --seed-map $M/hospital3_seed.yaml --out $M/hospital3_v2_raw.yaml --out-loc $M/hospital3_loc_raw.yaml
python3 scripts/clean_map.py --raw $M/hospital3_v2_raw.yaml --out $M/hospital3_v2.yaml
python3 scripts/floor_mask.py --floor-npz $M/hospital3_floor.npz --map $M/hospital3_v2.yaml --out $M/hospital3.yaml
python3 scripts/clean_map.py --raw $M/hospital3_loc_raw.yaml --out $M/hospital3_loc.yaml
ROS_DOMAIN_ID=48 ./run_step_a.sh --scenarios ../map3_hospital/config/scenarios.yaml --results ../map3_hospital/results_stepA
```

Lưu ý: chạy lại phải khởi động lại Gazebo (xoá rồi tạo lại cảm biến bản đồ trong cùng Gazebo làm rò ~7 GB bộ nhớ và
có lúc plugin không phát dữ liệu).

## Bước B (đã chạy 22/10/2026: 4 ngăn × 25 cặp)

```
P=$PWD; M3=$P/map3_hospital
step_b/run_map.sh --domain 46 --port 11347 --world $M3/world/hospital3.world \
    --model-path $P/third_party/aws-robomaker-hospital-world/fuel_models:$P/map2_clinic/world/fuel_models:/usr/share/gazebo-11/models \
    --map $M3/maps/hospital3.yaml --map-loc $M3/maps/hospital3_loc.yaml --spawn 39.88 15.53 \
    --pairs $M3/results_stepB/partA/pairs_H.csv --results map3_hospital/results_stepB/partA
# ngăn B: domain 47 cổng 11348; C: domain 49 cổng 11350; D: domain 50 cổng 11351
```
Kết quả: thành công FM2 90%, A* 88%, Voronoi 83%, ThetaStar 77%; bộ chọn H1 khoảng cách tới oracle 0,252 (thấp nhất).
Chi tiết: `results_stepB/evaluation.md`, `results_stepB/bootstrap_regret.md`, `results_repeat/repeatability.md`.
