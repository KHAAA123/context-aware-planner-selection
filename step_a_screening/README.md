# Bước A: sàng lọc tìm 3 thuật toán đại diện

**Phương án đã chốt:** một bản đồ AWS Hospital World, giữ nguyên nội thất gốc, không tự thêm vật cản.
200 cặp điểm đi–đến rút ngẫu nhiên MỘT LẦN trong vùng liên thông chính (seed cố định), mọi planner chạy
trên đúng các cặp đó. 8 ứng viên thuộc 6 họ: A*, Smac 2D (lưới); Theta* (any-angle); Theta* có phạt gần vật cản;
Hybrid-A* (Reeds-Shepp), Smac Lattice (động học); FM² (trường lan truyền); Voronoi (khoảng hở).
Tham chiếu, không xét Pareto: Dijkstra, Geodesic (đường ngắn nhất liên tục, cận dưới của L).
Robot **không di chuyển** ở bước này. Pareto trên (L↓, d_mean↑, n_turn↓, tỷ lệ tìm được↑) có ngưỡng bằng nhau
1 ô → 3 ứng viên cho Bước B.

## Cấu trúc

```
config/frozen_params.yaml   tham số đóng băng (footprint 0.46 x 0.46 m, R = 0.10, d_safe = 0.33 m, quy tắc chạy thử)
config/scenarios.yaml       một cấu hình H; cửa phòng (tuỳ chọn, để phân nhóm); phần dự phòng H_clutter
config/nav2_step_a.yaml     Nav2 Humble: 5 plugin planner + global costmap
config/nav2_jetson_foxy.yaml   chỉ dùng trên Jetson để hiệu chuẩn thời gian
launch/step_a.launch.py     map_server + planner_server + TF tĩnh
docker/                     Dockerfile, run.sh, setup_hospital_world.sh (cố định phiên bản world + mô hình Fuel)
scripts/                    các việc bên dưới
maps/                       bản đồ; maps/README.md hướng dẫn quét AWS Hospital World
results/                    kết quả thật; results_test/ là kết quả chạy thử trên bản đồ giả lập
```

## Thứ tự chạy

Nhanh nhất: `./run_step_a.sh` (cần `colcon build` trong `../nav2_ws` trước) chạy việc 4–11 trên `maps/hospital.yaml`.
Kết quả chính thức hiện tại: bản đồ v2, `results/`; bản đồ v1: `results_v1/`; kiểm tra plugin C++: `results_cppcheck/`.

| Việc | Lệnh | Cần ROS? |
|---|---|---|
| 1 | `docker build -t hospital_nav:humble --build-arg UID=$(id -u) --build-arg GID=$(id -g) docker/` rồi `docker/run.sh` | – |
| 2 | `docker/setup_hospital_world.sh` (clone commit 7161eb8, tải mô hình Fuel, đóng gói lưu trữ) | – |
| 3 | Quét bản đồ → `maps/hospital.yaml` (xem `maps/README.md`); tuỳ chọn khai báo `doors` trong `config/scenarios.yaml` | Có |
| 4 | `python3 scripts/gen_pairs.py --pilot` (50 cặp thử, seed riêng, `results_pilot/`) rồi không tham số (200 cặp chính thức) | Không |
| 5 | Terminal 1: `ros2 launch launch/step_a.launch.py map:=$PWD/maps/hospital.yaml` | Có |
| 6 | `python3 scripts/voronoi_planner.py` và `python3 scripts/fm2_planner.py` | Không |
| 7 | Terminal 2: `python3 scripts/run_planners.py` (chạy tiếp được nếu bị ngắt) | Có |
| 8 | `python3 scripts/metrics.py` (in thêm kiểm tra A* = Dijkstra) | Không |
| 9 | Jetson: `calibrate_jetson.py --mode jetson`; laptop: `--mode factor` → ghi `jetson_factor_k` | Có |
| 10 | `python3 scripts/pareto.py` → `results/pareto_summary.md`, `results/figures/` | Không |
| 11 | `python3 scripts/pair_features.py` → đặc điểm từng cặp để phân nhóm ở Bước B | Không |

### Quy tắc chạy thử (đặt ra trước khi xem kết quả)
Chạy việc 4–10 với 50 cặp. Nếu `pareto_summary.md` báo **≥ 80 % cặp cho đường gần như giống nhau ở
mọi planner** (L và d_min lệch ≤ 1 ô), bật cấu hình dự phòng `H_clutter` trong `config/scenarios.yaml`,
chạy `scripts/make_map_variants.py`, đổi `sample_map` của nhóm H sang bản đồ đó, rồi chạy lại từ việc 4.
Ghi rõ việc này trong bài báo.

## Chạy thử không cần ROS (đã kiểm tra)

```
python3 scripts/make_test_map.py
python3 scripts/make_map_variants.py --scenarios config/scenarios_test.yaml
python3 scripts/gen_pairs.py --scenarios config/scenarios_test.yaml --n 50 --results results_test
python3 scripts/voronoi_planner.py --scenarios config/scenarios_test.yaml --results results_test
python3 scripts/metrics.py --scenarios config/scenarios_test.yaml --results results_test
python3 scripts/pair_features.py --scenarios config/scenarios_test.yaml --results results_test
python3 scripts/pareto.py --scenarios config/scenarios_test.yaml --results results_test
```

## Ghi chú từ lần chạy thử với Nav2 thật (bản đồ giả lập, 50 cặp)

- Cả 5 planner Nav2 tìm được đường cho 50/50 cặp; thời gian trung vị trên laptop: A* 3 ms, Theta* 8 ms,
  Smac 2D 8 ms, Lattice 18 ms.
- **A* và Dijkstra không cho cùng độ dài** (chỉ 26 % cặp lệch ≤ 1 ô). Lý do: cả hai tối ưu *chi phí* trên
  costmap (có vùng inflation), không tối ưu độ dài, và NavFn trích đường bằng gradient trên trường thế nên
  hình học khác nhau. Phép kiểm tra "A* = Dijkstra" theo độ dài vì vậy không áp dụng; Dijkstra chỉ còn là tham chiếu.
- **d_min bị nút cổ chai quyết định:** hầu hết đường phải qua cửa rộng 1 m nên d_min của mọi planner ≈ 0,5 m.
  d_mean phân biệt rõ hơn (Voronoi 1,47 m, các planner khác 0,89–0,99 m). Đề xuất dùng d_mean làm tiêu chí
  Pareto, giữ d_min cho lớp lọc an toàn (chờ nhóm quyết định).

## Chạy thử lần 2 trên bản đồ AWS (50 cặp, `results_pilot/`)

- Lần 1 (5 ứng viên): chỉ 2 đỉnh (ThetaStar, Voronoi); d_min của mọi planner lệch <= 1 ô ở 83–93 % cặp
  (cửa hẹp quyết định) → chốt d_mean làm tiêu chí Pareto, d_min để lọc an toàn ở Bước B.
- Lần 2 (8 ứng viên): mặt Pareto = ThetaStar, FM2, Voronoi (ThetaStarSafe tương đương ThetaStar).
  Theo từng cặp: FM2 dài hơn ThetaStar ở 100 % cặp (trung vị +1,1 m), d_mean lớn hơn ở 98 % (+0,25 m);
  Voronoi dài hơn FM2 ở 100 % (+3,7 m), d_mean lớn hơn ở 98 % (+0,22 m), nhiều hơn 9 lần rẽ.
  L / Geodesic (trung vị): ThetaStar 1,03; FM2 1,08; Voronoi 1,24.
- Hybrid: mô hình Dubins (chỉ tiến) chỉ tìm được 36/50 vì hướng ban đầu ngẫu nhiên → đổi Reeds-Shepp: 49/50.
  Lattice: 46/50.
- Phân tích độ nhạy với d_min: chỉ còn ThetaStar không bị trội.
- FM2 và Voronoi đang là bản Python: nếu là đỉnh thì phải viết plugin C++ cho Bước B và đo thời gian trên Jetson
  (FM2 giải Fast Marching trên toàn bản đồ mỗi lần gọi).

## Trạng thái

- Image `hospital_nav:humble` đã build (Humble, Nav2, SLAM Toolbox, Gazebo 11.10.2).
- Đã chạy thật trong container trên bản đồ giả lập: launch, `run_planners.py` (5 planner Nav2), metrics,
  đặc điểm cặp, Pareto.
- Đã chạy `docker/setup_hospital_world.sh`: commit 7161eb8, 44 mô hình Fuel, bản lưu
  `third_party/aws_hospital_world_7161eb8_20261020.tar.gz`. World nạp trong gzserver 11 không thiếu mô hình
  (cần `source /usr/share/gazebo/setup.sh` trước khi thêm GAZEBO_MODEL_PATH).
- Chưa làm: quét bản đồ AWS Hospital World (cần giao diện: `docker/run.sh` có X11), hiệu chuẩn trên Jetson Foxy.
- Thông số robot đã đủ, gồm khoảng cách hai bánh 0,38 m.
