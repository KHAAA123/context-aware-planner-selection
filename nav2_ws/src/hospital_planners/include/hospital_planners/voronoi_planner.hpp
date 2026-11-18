// Planner Voronoi (bản C++ của step_a_screening/scripts/voronoi_planner.py):
//   1. C-space: ô có khoảng hở >= bán kính nội tiếp.
//   2. Làm mảnh C-space (Zhang & Suen 1984) -> xương ~ sơ đồ Voronoi tổng quát.
//   3. A* (8 láng giềng, heuristic Euclid) trên các điểm ảnh xương.
//   4. Nối điểm đi/đến vào xương bằng BFS 8 láng giềng trong C-space.
// Xương và đồ thị chỉ dựng lại khi costmap đổi.
#pragma once

#include <cstdint>
#include <vector>

#include "hospital_planners/planner_base.hpp"

namespace hospital_planners
{

class VoronoiPlanner : public GridPlannerBase
{
protected:
  void declareParameters(const rclcpp_lifecycle::LifecycleNode::SharedPtr &) override {}
  void rebuild() override;
  std::vector<CellPoint> plan(int sx, int sy, int gx, int gy) override;

private:
  // chỉ số ảnh (hàng r từ trên xuống, như Python) <-> ô costmap (my từ dưới lên)
  int img(int r, int c) const {return r * grid_.w + c;}
  bool toSkeleton(int r0, int c0, std::vector<int> & chain);   // chain: từ (r0, c0) tới ô xương
  bool astar(int s, int g, std::vector<int> & out);

  std::vector<uint8_t> ok_, skel_, node_;   // node_: điểm xương có ít nhất một láng giềng xương
  std::vector<double> g_;   // double: so với giá trị trong hàng đợi (double) để nhận ra mục cũ
  std::vector<int> parent_;
  std::vector<uint32_t> stamp_;
  uint32_t query_{0};
};

}  // namespace hospital_planners
