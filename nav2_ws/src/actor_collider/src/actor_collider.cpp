// Plugin thế giới Gazebo Classic: với mỗi actor (người đi bộ của HuNavSim) tạo một mô hình có hình trụ va chạm (không có
// hình hiển thị) và đặt nó trùng vị trí actor. Actor của Gazebo Classic không có hình va chạm nên cảm biến tia CPU (LiDAR
// của robot) không thấy người; hình trụ này làm người "nhìn thấy được" như ngoài đời.
//   <plugin name="actor_collider" filename="libActorCollider.so"><radius>0.25</radius><height>1.7</height>
//     <rate>100</rate><lift>0.05</lift><static>true</static></plugin>
// Hiệu năng (đo RTF, GHI_NHO mục 6e/G5): trụ cách sàn `lift` m (không sinh tiếp xúc với sàn ở mỗi bước); mô hình tĩnh
// (`static`) để ODE bỏ qua cặp trụ–vật tĩnh (tường, nội thất), robot (động) vẫn va chạm và LiDAR vẫn thấy; cập nhật vị trí
// `rate` Hz thay vì mỗi bước vật lý.
#include <sstream>
#include <string>
#include <vector>

#include <gazebo/common/Events.hh>
#include <gazebo/common/Plugin.hh>
#include <gazebo/physics/physics.hh>
#include <ignition/math/Pose3.hh>

namespace gazebo
{
class ActorCollider : public WorldPlugin
{
public:
  void Load(physics::WorldPtr world, sdf::ElementPtr sdf) override
  {
    world_ = world;
    if (sdf->HasElement("radius")) radius_ = sdf->Get<double>("radius");
    if (sdf->HasElement("height")) height_ = sdf->Get<double>("height");
    if (sdf->HasElement("rate")) period_ = 1.0 / sdf->Get<double>("rate");
    if (sdf->HasElement("lift")) lift_ = sdf->Get<double>("lift");
    if (sdf->HasElement("static")) static_ = sdf->Get<bool>("static");
    conn_ = event::Events::ConnectWorldUpdateBegin(std::bind(&ActorCollider::OnUpdate, this, std::placeholders::_1));
  }

private:
  struct Entry
  {
    physics::ModelPtr actor, collider;
    std::string name;
  };

  void OnUpdate(const common::UpdateInfo & info)
  {
    if (!spawned_) {
      for (auto m : world_->Models()) {
        if (!boost::dynamic_pointer_cast<physics::Actor>(m)) continue;
        Entry e{m, nullptr, m->GetName() + "_collider"};
        std::ostringstream s;
        s << "<sdf version='1.6'><model name='" << e.name << "'><static>" << (static_ ? "true" : "false")
          << "</static><pose>0 0 -20 0 0 0</pose><link name='link'><kinematic>true</kinematic><gravity>false</gravity>"
          << "<collision name='body'><pose>0 0 " << height_ / 2 << " 0 0 0</pose><geometry><cylinder><radius>"
          << radius_ << "</radius><length>" << height_ << "</length></cylinder></geometry></collision></link>"
          << "</model></sdf>";
        world_->InsertModelString(s.str());
        entries_.push_back(e);
      }
      spawned_ = true;
      return;
    }
    if ((info.simTime - last_).Double() < period_) return;
    last_ = info.simTime;
    for (auto & e : entries_) {
      if (!e.collider) e.collider = world_->ModelByName(e.name);   // mô hình được chèn bất đồng bộ: chờ tới khi có
      if (!e.collider) continue;
      const auto pos = e.actor->WorldPose().Pos();
      e.collider->SetWorldPose(ignition::math::Pose3d(pos.X(), pos.Y(), lift_, 0, 0, 0));
    }
  }

  physics::WorldPtr world_;
  event::ConnectionPtr conn_;
  double radius_{0.25};
  double height_{1.7};
  double period_{0.01};
  double lift_{0.05};
  bool static_{true};
  bool spawned_{false};
  common::Time last_;
  std::vector<Entry> entries_;
};
GZ_REGISTER_WORLD_PLUGIN(ActorCollider)
}  // namespace gazebo
