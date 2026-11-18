// Lưới dùng chung cho các planner: vật cản lấy từ costmap Nav2, khoảng cách Euclid tới vật cản.
// Quy ước giống step_a_screening/scripts/common.py: ô vật cản = LETHAL_OBSTACLE hoặc NO_INFORMATION
// (vùng đệm inflation vẫn là ô trống), khoảng cách tính từ tâm ô tới tâm ô vật cản gần nhất.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "nav2_costmap_2d/costmap_2d.hpp"

namespace hospital_planners
{

struct Grid
{
  int w{0}, h{0};             // mx: 0..w-1, my: 0..h-1 (my = 0 ở đáy, như Costmap2D)
  double res{0.0}, ox{0.0}, oy{0.0};
  std::vector<uint8_t> occ;   // 1 = vật cản
  std::vector<float> edt;     // khoảng cách (m) tới ô vật cản gần nhất
  std::size_t signature{0};   // băm nội dung costmap, để biết bản đồ có đổi không

  int index(int mx, int my) const {return my * w + mx;}
  bool inside(int mx, int my) const {return mx >= 0 && my >= 0 && mx < w && my < h;}
  double wx(double mx) const {return ox + (mx + 0.5) * res;}
  double wy(double my) const {return oy + (my + 0.5) * res;}
};

// Đọc costmap vào lưới; trả về true nếu nội dung hoặc kích thước đổi (khi đó đã tính lại edt).
// Người gọi phải giữ mutex của costmap.
bool updateGrid(const nav2_costmap_2d::Costmap2D & costmap, Grid & grid);

// Biến đổi khoảng cách Euclid chính xác (Felzenszwalb & Huttenlocher 2012), đơn vị mét.
void distanceTransform(Grid & grid);

}  // namespace hospital_planners
