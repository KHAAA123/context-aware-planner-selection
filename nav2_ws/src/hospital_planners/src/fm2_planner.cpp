#include "hospital_planners/fm2_planner.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <queue>
#include <tuple>
#include <utility>

#include "nav2_util/node_utils.hpp"
#include "pluginlib/class_list_macros.hpp"

namespace hospital_planners
{

namespace
{
constexpr uint8_t FAR = 0, TRIAL = 1, KNOWN = 2;
const double INF = std::numeric_limits<double>::infinity();
}  // namespace

void FM2Planner::declareParameters(const rclcpp_lifecycle::LifecycleNode::SharedPtr & node)
{
  nav2_util::declare_parameter_if_not_declared(node, name_ + ".saturation_m", rclcpp::ParameterValue(1.0));
  nav2_util::declare_parameter_if_not_declared(node, name_ + ".min_speed", rclcpp::ParameterValue(0.01));
  nav2_util::declare_parameter_if_not_declared(node, name_ + ".step_cells", rclcpp::ParameterValue(0.5));
  node->get_parameter(name_ + ".saturation_m", saturation_);
  node->get_parameter(name_ + ".min_speed", min_speed_);
  node->get_parameter(name_ + ".step_cells", step_);
}

void FM2Planner::rebuild()
{
  const int w = grid_.w, h = grid_.h;
  const std::size_t n = static_cast<std::size_t>(w) * h;
  ok_.assign(n, 0);
  speed_.assign(n, 0.0);
  for (int r = 0; r < h; ++r) {
    for (int c = 0; c < w; ++c) {
      const double e = grid_.edt[grid_.index(c, h - 1 - r)];
      ok_[img(r, c)] = e >= radius_;
      speed_[img(r, c)] = std::clamp((e - radius_) / (saturation_ - radius_), min_speed_, 1.0);
    }
  }
  RCLCPP_INFO(logger_, "%s: lưới %dx%d, %ld ô C-space, bão hoà tốc độ ở khoảng hở %.2f m", name_.c_str(), w, h,
    static_cast<long>(std::count(ok_.begin(), ok_.end(), 1)), saturation_);
}

// Nghiệm phương trình Eikonal tại (r, c) từ các láng giềng đã biết; bậc 2 khi có hai điểm cùng hướng.
double FM2Planner::solve(int r, int c) const
{
  const int w = grid_.w, h = grid_.h;
  std::pair<double, double> term[2];   // (hệ số c_i, giá trị t_i): c_i (T - t_i)^2
  int n = 0;
  for (int axis = 0; axis < 2; ++axis) {
    double best = INF, best2 = INF;
    for (int s = -1; s <= 1; s += 2) {
      const int r1 = r + (axis == 0 ? s : 0), c1 = c + (axis == 1 ? s : 0);
      if (r1 < 0 || c1 < 0 || r1 >= h || c1 >= w || state_[img(r1, c1)] != KNOWN) {
        continue;
      }
      const double a = t_[img(r1, c1)];
      if (a < best) {
        best = a;
        best2 = INF;
        const int r2 = r + (axis == 0 ? 2 * s : 0), c2 = c + (axis == 1 ? 2 * s : 0);
        if (r2 >= 0 && c2 >= 0 && r2 < h && c2 < w && state_[img(r2, c2)] == KNOWN && t_[img(r2, c2)] <= a) {
          best2 = t_[img(r2, c2)];
        }
      }
    }
    if (best < INF) {
      term[n++] = std::isfinite(best2) ? std::make_pair(2.25, (4.0 * best - best2) / 3.0) : std::make_pair(1.0, best);
    }
  }
  const double rhs = grid_.res / speed_[img(r, c)];
  if (n == 2 && term[1].second < term[0].second) {
    std::swap(term[0], term[1]);
  }
  double t = term[0].second + rhs / std::sqrt(term[0].first);
  if (n == 2 && t > term[1].second) {
    const double a = term[0].first + term[1].first;
    const double b = -2.0 * (term[0].first * term[0].second + term[1].first * term[1].second);
    const double cc = term[0].first * term[0].second * term[0].second +
      term[1].first * term[1].second * term[1].second - rhs * rhs;
    const double disc = b * b - 4.0 * a * cc;
    if (disc >= 0.0) {
      t = (-b + std::sqrt(disc)) / (2.0 * a);
    }
  }
  return t;
}

void FM2Planner::march(int goal)
{
  const int w = grid_.w, h = grid_.h;
  const std::size_t n = static_cast<std::size_t>(w) * h;
  t_.assign(n, INF);
  state_.assign(n, FAR);
  using Item = std::pair<double, int>;
  std::priority_queue<Item, std::vector<Item>, std::greater<Item>> heap;
  t_[goal] = 0.0;
  heap.emplace(0.0, goal);
  const int D[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
  while (!heap.empty()) {
    const auto [tv, i] = heap.top();
    heap.pop();
    if (state_[i] == KNOWN || tv > t_[i]) {
      continue;
    }
    state_[i] = KNOWN;
    const int r = i / w, c = i % w;
    for (const auto & d : D) {
      const int r2 = r + d[0], c2 = c + d[1];
      if (r2 < 0 || c2 < 0 || r2 >= h || c2 >= w) {
        continue;
      }
      const int j = img(r2, c2);
      if (!ok_[j] || state_[j] == KNOWN) {
        continue;
      }
      const double nt = solve(r2, c2);
      if (nt < t_[j]) {
        t_[j] = nt;
        state_[j] = TRIAL;
        heap.emplace(nt, j);
      }
    }
  }
}

double FM2Planner::interp(const std::vector<double> & a, double r, double c) const
{
  const int w = grid_.w, h = grid_.h;
  r = std::clamp(r, 0.0, h - 1.0);
  c = std::clamp(c, 0.0, w - 1.0);
  const int r0 = std::min(static_cast<int>(r), h - 2), c0 = std::min(static_cast<int>(c), w - 2);
  const double fr = r - r0, fc = c - c0;
  return (1 - fr) * ((1 - fc) * a[img(r0, c0)] + fc * a[img(r0, c0 + 1)]) +
         fr * ((1 - fc) * a[img(r0 + 1, c0)] + fc * a[img(r0 + 1, c0 + 1)]);
}

bool FM2Planner::descend(double r, double c, double gr, double gc, std::vector<CellPoint> & out)
{
  const int w = grid_.w, h = grid_.h;
  auto push = [&](double rr, double cc) {out.push_back({cc, h - 1 - rr});};
  push(r, c);
  double cur = interp(tf_, r, c);
  const int max_steps = static_cast<int>(4 * (w + h) / step_);
  for (int k = 0; k < max_steps; ++k) {
    if (std::hypot(r - gr, c - gc) <= 1.5) {
      push(gr, gc);
      return true;
    }
    const double dr = interp(dr_, r, c), dc = interp(dc_, r, c);
    const double norm = std::hypot(dr, dc);
    double qr = r, qc = c;
    if (norm > 1e-12) {
      qr = r - step_ * dr / norm;
      qc = c - step_ * dc / norm;
    }
    double val = interp(tf_, qr, qc);
    if (!(val < cur - 1e-12)) {   // kẹt: sang ô láng giềng có T nhỏ nhất
      const int ri = static_cast<int>(std::nearbyint(r)), ci = static_cast<int>(std::nearbyint(c));
      std::tuple<double, int, int> best{INF, 0, 0};
      for (int a = -1; a <= 1; ++a) {
        for (int b = -1; b <= 1; ++b) {
          if ((a || b) && ri + a >= 0 && ci + b >= 0 && ri + a < h && ci + b < w) {
            best = std::min(best, std::make_tuple(tf_[img(ri + a, ci + b)], ri + a, ci + b));
          }
        }
      }
      val = std::get<0>(best);
      if (!(val < std::min(cur, tf_[img(ri, ci)]))) {
        return false;
      }
      qr = std::get<1>(best);
      qc = std::get<2>(best);
    }
    r = qr;
    c = qc;
    cur = val;
    push(r, c);
  }
  return false;
}

std::vector<CellPoint> FM2Planner::plan(int sx, int sy, int gx, int gy)
{
  const int w = grid_.w, h = grid_.h;
  const int sr = h - 1 - sy, gr = h - 1 - gy;
  if (!ok_[img(sr, sx)] || !ok_[img(gr, gx)]) {
    return {};
  }
  march(img(gr, gx));
  if (state_[img(sr, sx)] != KNOWN) {
    return {};   // không cùng vùng liên thông
  }
  // T đã điền: ô chưa tới hoặc ngoài C-space = 2 x T lớn nhất (như fm2_planner.py)
  double tmax = 0.0;
  for (std::size_t i = 0; i < t_.size(); ++i) {
    if (state_[i] == KNOWN) {
      tmax = std::max(tmax, t_[i]);
    }
  }
  tf_.resize(t_.size());
  for (std::size_t i = 0; i < t_.size(); ++i) {
    tf_[i] = state_[i] == KNOWN ? t_[i] : 2.0 * tmax;
  }
  // np.gradient: sai phân trung tâm bên trong, một phía ở biên
  dr_.assign(tf_.size(), 0.0);
  dc_.assign(tf_.size(), 0.0);
  for (int r = 0; r < h; ++r) {
    for (int c = 0; c < w; ++c) {
      const int i = img(r, c);
      dr_[i] = r == 0 ? tf_[img(1, c)] - tf_[i] : r == h - 1 ? tf_[i] - tf_[img(h - 2, c)] :
        0.5 * (tf_[img(r + 1, c)] - tf_[img(r - 1, c)]);
      dc_[i] = c == 0 ? tf_[img(r, 1)] - tf_[i] : c == w - 1 ? tf_[i] - tf_[img(r, w - 2)] :
        0.5 * (tf_[img(r, c + 1)] - tf_[img(r, c - 1)]);
    }
  }
  std::vector<CellPoint> out;
  if (!descend(sr, sx, gr, gx, out)) {
    return {};
  }
  return out;
}

}  // namespace hospital_planners

PLUGINLIB_EXPORT_CLASS(hospital_planners::FM2Planner, nav2_core::GlobalPlanner)
