#include "hospital_planners/planner_base.hpp"

#include <algorithm>
#include <cmath>
#include <mutex>

#include "nav2_util/node_utils.hpp"
#include "tf2/LinearMath/Quaternion.h"

namespace hospital_planners
{

void GridPlannerBase::configure(
  const rclcpp_lifecycle::LifecycleNode::WeakPtr & parent, std::string name,
  std::shared_ptr<tf2_ros::Buffer>, std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros)
{
  auto node = parent.lock();
  name_ = name;
  logger_ = node->get_logger();
  costmap_ = costmap_ros->getCostmap();
  global_frame_ = costmap_ros->getGlobalFrameID();
  // mặc định: bán kính nội tiếp của footprint mà costmap tính (0.23 m với robot 0.46 x 0.46)
  nav2_util::declare_parameter_if_not_declared(
    node, name_ + ".inscribed_radius",
    rclcpp::ParameterValue(costmap_ros->getLayeredCostmap()->getInscribedRadius()));
  node->get_parameter(name_ + ".inscribed_radius", radius_);
  declareParameters(node);
  RCLCPP_INFO(logger_, "%s: bán kính nội tiếp %.3f m", name_.c_str(), radius_);
}

nav_msgs::msg::Path GridPlannerBase::createPlan(
  const geometry_msgs::msg::PoseStamped & start, const geometry_msgs::msg::PoseStamped & goal)
{
  nav_msgs::msg::Path path;
  path.header.frame_id = global_frame_;
  path.header.stamp = start.header.stamp;
  std::vector<CellPoint> cells;
  {
    std::unique_lock<nav2_costmap_2d::Costmap2D::mutex_t> lock(*(costmap_->getMutex()));
    if (updateGrid(*costmap_, grid_)) {
      rebuild();
    }
    // costmap gần như trống = chưa nhận bản đồ (đã gặp khi khởi động lại Nav2): từ chối thay vì vạch đường xuyên tường
    const auto n_occ = std::count(grid_.occ.begin(), grid_.occ.end(), 1);
    if (n_occ < static_cast<long>(grid_.occ.size() / 100)) {
      RCLCPP_WARN(logger_, "%s: costmap chỉ có %ld ô vật cản (< 1%%), chưa có bản đồ?", name_.c_str(),
        static_cast<long>(n_occ));
      return path;
    }
    const int sx = static_cast<int>(std::floor((start.pose.position.x - grid_.ox) / grid_.res));
    const int sy = static_cast<int>(std::floor((start.pose.position.y - grid_.oy) / grid_.res));
    const int gx = static_cast<int>(std::floor((goal.pose.position.x - grid_.ox) / grid_.res));
    const int gy = static_cast<int>(std::floor((goal.pose.position.y - grid_.oy) / grid_.res));
    if (!grid_.inside(sx, sy) || !grid_.inside(gx, gy)) {
      RCLCPP_WARN(logger_, "%s: điểm đi hoặc đến nằm ngoài bản đồ", name_.c_str());
      return path;
    }
    cells = plan(sx, sy, gx, gy);
  }
  if (cells.empty()) {
    return path;   // planner_server coi đường rỗng là thất bại
  }
  for (const auto & c : cells) {
    geometry_msgs::msg::PoseStamped p;
    p.header = path.header;
    p.pose.position.x = grid_.wx(c.mx);
    p.pose.position.y = grid_.wy(c.my);
    path.poses.push_back(p);
  }
  path.poses.front().pose.position = start.pose.position;
  path.poses.back().pose.position = goal.pose.position;
  // hướng mỗi điểm theo đoạn tới điểm kế tiếp; điểm cuối lấy hướng đích
  for (std::size_t i = 0; i + 1 < path.poses.size(); ++i) {
    const auto & a = path.poses[i].pose.position;
    const auto & b = path.poses[i + 1].pose.position;
    tf2::Quaternion q;
    q.setRPY(0.0, 0.0, std::atan2(b.y - a.y, b.x - a.x));
    path.poses[i].pose.orientation.x = q.x();
    path.poses[i].pose.orientation.y = q.y();
    path.poses[i].pose.orientation.z = q.z();
    path.poses[i].pose.orientation.w = q.w();
  }
  path.poses.back().pose.orientation = goal.pose.orientation;
  return path;
}

}  // namespace hospital_planners
