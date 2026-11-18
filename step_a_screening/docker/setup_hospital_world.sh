#!/usr/bin/env bash
# Cố định phiên bản AWS RoboMaker Hospital World (repo đã archive) kèm mô hình nội thất từ Gazebo Fuel.
# Chạy MỘT LẦN (trong container hoặc trên máy có python3 + pip + git):
#   docker/setup_hospital_world.sh
# Kết quả:
#   third_party/aws-robomaker-hospital-world/   mã nguồn ở commit cố định + fuel_models/
#   third_party/aws_hospital_world_<commit>_<ngày>.tar.gz   bản lưu trữ để không phụ thuộc Fuel về sau
# Lưu ý giấy phép: mã AWS theo MIT-0; mô hình Fuel có giấy phép riêng (thường CC-BY) -> ghi nguồn trong bài.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="$(cd "$HERE/../.." && pwd)"
DEST="$PROJECT/third_party/aws-robomaker-hospital-world"
REPO=https://github.com/aws-robotics/aws-robomaker-hospital-world.git
BRANCH=ros2
COMMIT=7161eb8448f5cba6a469da7a79ae5d660b0b7f58   # đầu nhánh ros2, 29/07/2021

mkdir -p "$PROJECT/third_party"
if [ ! -d "$DEST/.git" ]; then
  git clone -b "$BRANCH" "$REPO" "$DEST"
fi
git -C "$DEST" checkout -q "$COMMIT"
echo "Commit: $(git -C "$DEST" rev-parse HEAD)"

if [ ! -d "$DEST/fuel_models" ] || [ -z "$(ls -A "$DEST/fuel_models" 2>/dev/null)" ]; then
  python3 -m pip install --user -q -r "$DEST/requirements.txt"
  # Danh sách mô hình lấy đúng từ setup.sh của repo.
  (cd "$DEST" && bash setup.sh)
fi
echo "Số mô hình Fuel đã tải: $(ls "$DEST/fuel_models" | wc -l)"

STAMP=$(date +%Y%m%d)
ARCHIVE="$PROJECT/third_party/aws_hospital_world_${COMMIT:0:7}_${STAMP}.tar.gz"
tar -czf "$ARCHIVE" -C "$PROJECT/third_party" aws-robomaker-hospital-world
echo "Đã lưu: $ARCHIVE"
echo
echo "Mở thử trong Gazebo Classic 11:"
echo "  source /usr/share/gazebo/setup.sh   # giữ đường dẫn mô hình mặc định (sun, ground_plane)"
echo "  export GAZEBO_MODEL_PATH=\$GAZEBO_MODEL_PATH:$DEST/models:$DEST/fuel_models"
echo "  gazebo $DEST/worlds/hospital.world"
