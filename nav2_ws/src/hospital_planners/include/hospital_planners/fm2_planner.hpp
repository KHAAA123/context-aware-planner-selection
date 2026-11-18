// Planner FM2 - Fast Marching Square (bản C++ của step_a_screening/scripts/fm2_planner.py):
//   1. C-space: ô có khoảng hở >= bán kính nội tiếp r.
//   2. Tốc độ V = clip((edt - r) / (saturation - r), min_speed, 1).
//   3. Thời gian đến T: Fast Marching từ điểm đích (4 láng giềng, sơ đồ bậc 2 khi đủ điểm, như scikit-fmm).
//   4. Đường: đi xuống gradient của T (sai phân trung tâm, nội suy song tuyến), bước step_cells ô; nếu bước
//      liên tục không làm T giảm thì sang ô láng giềng có T nhỏ nhất.
// Tham số: <tên>.saturation_m (1.0), <tên>.min_speed (0.01), <tên>.step_cells (0.5), <tên>.inscribed_radius.
#pragma once

#include <cstdint>
#include <vector>

#include "hospital_planners/planner_base.hpp"

namespace hospital_planners
{

class FM2Planner : public GridPlannerBase
{
protected:
  void declareParameters(const rclcpp_lifecycle::LifecycleNode::SharedPtr & node) override;
  void rebuild() override;
  std::vector<CellPoint> plan(int sx, int sy, int gx, int gy) override;

private:
  int img(int r, int c) const {return r * grid_.w + c;}
  void march(int goal);                               // tính T_ (ảnh, hàng từ trên xuống)
  double solve(int r, int c) const;
  double interp(const std::vector<double> & a, double r, double c) const;
  bool descend(double r, double c, double gr, double gc, std::vector<CellPoint> & out);

  double saturation_{1.0}, min_speed_{0.01}, step_{0.5};
  std::vector<uint8_t> ok_, state_;
  std::vector<double> speed_, t_, tf_, dr_, dc_;
};

}  // namespace hospital_planners
