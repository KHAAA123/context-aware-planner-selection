# Mô hình robot giao thuốc (digital twin) cho Bước B

```
scripts/convert_stl.py      Full.stl (CAD, mm, Y lên) -> meshes/hospital_robot.stl (m, x trước, z lên, gốc base_footprint)
meshes/hospital_robot.stl   53 703 tam giác (giảm từ 574 860, gom đỉnh ô 4 mm), chỉ để hiển thị
urdf/hospital_robot.urdf    URDF + plugin Gazebo (diff drive, LiDAR, joint states); @MESH_DIR@ do launch điền
launch/hospital_sim.launch.py   AWS Hospital World + robot + RViz (rviz/robot.rviz)
```

Chạy (trong container `hospital_nav`, từ `~/hospital_delivery_robot`):
```
ros2 launch robot_model/launch/hospital_sim.launch.py          # x:=, y:=, yaw:=, gui:=false, rviz:=false
python3 step_a_screening/scripts/teleop_hold.py                # lái thử
```
Vị trí mặc định (0; 11,9) là chỗ thoáng nhất bản đồ. **Không** dùng (0, −3) như TurtleBot3: điểm đó nằm trong
vùng vật cản của bản đồ, robot cao 1,14 m bị kẹt và đổ.

## Số đo lấy từ CAD
- Hộp bao 0,48 × 0,47 × 1,14 m; chân đế vuông bo góc, thân trụ r ≈ 0,225 m, mặt trên nghiêng.
- Bánh chủ động: đường kính 100 mm, tâm ở y = ±0,19 m (khoảng cách 0,38 m), x = 0.
- LiDAR (RPLIDAR A1M8): tâm đầu quét x = 0,190, y = 0,008 m (phía trước), đế trên tấm khung ở z = 0,30 m,
  đỉnh 0,39 m. Ở độ cao quét, thân robot hình chữ C che **138° phía sau**: chỉ quét được cung ±111°.
- Hướng trước = phía LiDAR = −X của file CAD (`convert_stl.py --front`). **Nhóm đã xác nhận (2026-10-20).**
  Lỗ tròn ở phía sau là lỗ luồn dây điện, không phải cảm biến.
- Hai bánh chủ động + **4 bánh đa hướng ở bốn góc** (nhóm xác nhận). Trong CAD bốn cụm này cách sàn 30 mm.

## Giả định (chưa có số đo, cần nhóm xác nhận hoặc cung cấp)
| Đại lượng | Giá trị dùng | Ghi chú |
|---|---|---|
| Mặt phẳng quét LiDAR | z = 0,355 m | giữa đầu quét trong CAD |
| Khối lượng, trọng tâm | 47 kg, z = 0,35 m | quán tính như trụ đặc r 0,23 m cao 1,14 m |
| Bánh đa hướng | 4 cầu r 0,025 m ở (±0,18; ±0,20), μ = 0, chạm sàn, tiếp xúc cứng (kp 1e7) | lăn tự do mọi hướng nên mô hình bằng cầu không ma sát. Đã thử 3 cách (tăng tốc 0,7 m/s rồi phanh): nâng 3 mm chúi tới 1,7°; chạm sàn mềm (kp 1e5) 2,7°; chạm sàn cứng 0,0°, odometry vẫn lệch ~2% |
| LiDAR | 5,5 Hz, 444 tia trong ±111° (0,5°), 0,15–12 m, nhiễu σ = 1 cm | theo datasheet A1M8 |
| Gia tốc bánh | 0,8 m/s² (giới hạn vật lý của plugin); controller ở Bước B giới hạn 0,4 m/s² | |

## Lựa chọn mô hình hoá (đã kiểm tra)
- Va chạm bằng khối đơn giản (hộp chân đế 0,03–0,30 m, trụ thân 0,40–1,14 m), chừa khe 0,30–0,40 m cho
  mặt phẳng quét. Khe hẹp hơn (0,33–0,38 m) làm Gazebo bắt nhầm tia vào thân robot khi robot chúi 0,6°.
- Bánh chủ động va chạm hình **cầu**, kp = 1e7, kd = 100, μ = 1. Trụ rộng 4 cm chạm sàn ở mép ngoài (khoảng
  cách bánh hiệu dụng 0,42 m), và tiếp xúc mềm (kp 1e5) làm bánh lún 5 mm: cả hai gây trượt khoảng 10%.
- Kết quả chạy thử (0,5 m/s trong 4 s; quay 0,8 rad/s trong π/0,8 s): odometry lệch vị trí thật **2,0%** khi đi
  thẳng và **2,0%** khi quay; robot không chúi (0,0° khi tăng tốc/phanh); LiDAR không có tia nào chạm thân ở góc chúi
  0 đến 0,03 rad. Cửa sổ lái `teleop_hold.py` giới hạn gia tốc 0,4 m/s² (a_max của robot).
- Odometry từ encoder (`odometry_source 0`), không phải pose thật, để Bước B có sai số như robot thật.
