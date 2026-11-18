// Phần chung của các planner lưới: vòng đời plugin Nav2, đọc costmap, đổi toạ độ, đóng gói nav_msgs/Path.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "geometry_msgs/msg/pose_stamped.hpp"
#include "nav2_core/global_planner.hpp"
#include "nav2_costmap_2d/costmap_2d_ros.hpp"
#include "nav_msgs/msg/path.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_lifecycle/lifecycle_node.hpp"

#include "hospital_planners/grid.hpp"

namespace hospital_planners
{

struct CellPoint
{
  double mx, my;   // toạ độ ô liên tục (tâm ô = số nguyên)
};

class GridPlannerBase : public nav2_core::GlobalPlanner
{
public:
  void configure(
    const rclcpp_lifecycle::LifecycleNode::WeakPtr & parent, std::string name,
    std::shared_ptr<tf2_ros::Buffer> tf, std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros) override;
  void cleanup() override {}
  void activate() override {}
  void deactivate() override {}
  nav_msgs::msg::Path createPlan(
    const geometry_msgs::msg::PoseStamped & start, const geometry_msgs::msg::PoseStamped & goal) override;

protected:
  // Gọi khi bản đồ đổi (grid_ đã có occ và edt mới).
  virtual void rebuild() = 0;
  // Đường giữa hai ô (đã kiểm tra nằm trong bản đồ); rỗng nếu không tìm được.
  virtual std::vector<CellPoint> plan(int sx, int sy, int gx, int gy) = 0;
  virtual void declareParameters(const rclcpp_lifecycle::LifecycleNode::SharedPtr & node) = 0;

  std::string name_;
  rclcpp::Logger logger_{rclcpp::get_logger("hospital_planners")};
  nav2_costmap_2d::Costmap2D * costmap_{nullptr};
  std::string global_frame_;
  double radius_{0.23};     // tâm robot đứng được nếu khoảng hở >= radius_ (bán kính nội tiếp)
  Grid grid_;
};

}  // namespace hospital_planners
