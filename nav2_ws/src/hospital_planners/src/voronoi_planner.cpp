#include "hospital_planners/voronoi_planner.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <functional>
#include <queue>
#include <utility>

#include "pluginlib/class_list_macros.hpp"

namespace hospital_planners
{

namespace
{
// thứ tự láng giềng giống voronoi_planner.py: (dr, dc)
const int NB[8][2] = {{-1, -1}, {-1, 0}, {-1, 1}, {0, -1}, {0, 1}, {1, -1}, {1, 0}, {1, 1}};

// Zhang & Suen (1984): hai bước con, xoá điểm biên tới khi không đổi. Ảnh ngoài biên coi là 0.
void thin(std::vector<uint8_t> & im, int w, int h)
{
  auto at = [&](int r, int c) -> int {return (r < 0 || c < 0 || r >= h || c >= w) ? 0 : im[r * w + c];};
  std::vector<int> del;
  bool changed = true;
  while (changed) {
    changed = false;
    for (int step = 0; step < 2; ++step) {
      del.clear();
      for (int r = 0; r < h; ++r) {
        for (int c = 0; c < w; ++c) {
          if (!im[r * w + c]) {
            continue;
          }
          // P2..P9: N, NE, E, SE, S, SW, W, NW
          const int p[8] = {at(r - 1, c), at(r - 1, c + 1), at(r, c + 1), at(r + 1, c + 1),
            at(r + 1, c), at(r + 1, c - 1), at(r, c - 1), at(r - 1, c - 1)};
          int b = 0, a = 0;
          for (int k = 0; k < 8; ++k) {
            b += p[k];
            a += (p[k] == 0 && p[(k + 1) % 8] == 1);
          }
          if (b < 2 || b > 6 || a != 1) {
            continue;
          }
          const bool ok = step == 0 ?
            (p[0] * p[2] * p[4] == 0 && p[2] * p[4] * p[6] == 0) :
            (p[0] * p[2] * p[6] == 0 && p[0] * p[4] * p[6] == 0);
          if (ok) {
            del.push_back(r * w + c);
          }
        }
      }
      for (int i : del) {
        im[i] = 0;
      }
      changed = changed || !del.empty();
    }
  }
}
}  // namespace

void VoronoiPlanner::rebuild()
{
  const int w = grid_.w, h = grid_.h;
  const std::size_t n = static_cast<std::size_t>(w) * h;
  ok_.assign(n, 0);
  for (int r = 0; r < h; ++r) {
    for (int c = 0; c < w; ++c) {
      ok_[img(r, c)] = grid_.edt[grid_.index(c, h - 1 - r)] >= radius_;
    }
  }
  skel_ = ok_;
  thin(skel_, w, h);
  node_.assign(n, 0);
  std::size_t count = 0;
  for (int r = 0; r < h; ++r) {
    for (int c = 0; c < w; ++c) {
      if (!skel_[img(r, c)]) {
        continue;
      }
      for (const auto & d : NB) {
        const int r2 = r + d[0], c2 = c + d[1];
        if (r2 >= 0 && c2 >= 0 && r2 < h && c2 < w && skel_[img(r2, c2)]) {
          node_[img(r, c)] = 1;
          ++count;
          break;
        }
      }
    }
  }
  g_.assign(n, 0.0);
  parent_.assign(n, -1);
  stamp_.assign(n, 0);
  query_ = 0;
  const auto n_occ = std::count(grid_.occ.begin(), grid_.occ.end(), 1);
  const auto n_ok = std::count(ok_.begin(), ok_.end(), 1);
  RCLCPP_INFO(logger_, "%s: lưới %dx%d, %ld ô vật cản, %ld ô C-space, xương Voronoi %zu nút",
    name_.c_str(), w, h, static_cast<long>(n_occ), static_cast<long>(n_ok), count);
}

bool VoronoiPlanner::toSkeleton(int r0, int c0, std::vector<int> & chain)
{
  const int w = grid_.w, h = grid_.h;
  const int s = img(r0, c0);
  chain.clear();
  if (!ok_[s]) {
    return false;
  }
  if (node_[s]) {
    chain.push_back(s);
    return true;
  }
  ++query_;
  std::deque<int> q{s};
  stamp_[s] = query_;
  parent_[s] = -1;
  while (!q.empty()) {
    const int cur = q.front();
    q.pop_front();
    const int r = cur / w, c = cur % w;
    for (const auto & d : NB) {
      const int r2 = r + d[0], c2 = c + d[1];
      if (r2 < 0 || c2 < 0 || r2 >= h || c2 >= w) {
        continue;
      }
      const int nxt = img(r2, c2);
      if (stamp_[nxt] == query_ || !ok_[nxt]) {
        continue;
      }
      stamp_[nxt] = query_;
      parent_[nxt] = cur;
      if (node_[nxt]) {
        for (int i = nxt; i != -1; i = parent_[i]) {
          chain.push_back(i);
        }
        std::reverse(chain.begin(), chain.end());
        return true;
      }
      q.push_back(nxt);
    }
  }
  return false;
}

bool VoronoiPlanner::astar(int s, int g, std::vector<int> & out)
{
  const int w = grid_.w, h = grid_.h;
  const int gr = g / w, gc = g % w;
  auto heur = [&](int i) {return std::hypot(static_cast<double>(i / w - gr), static_cast<double>(i % w - gc));};
  using Item = std::pair<double, int>;
  std::priority_queue<Item, std::vector<Item>, std::greater<Item>> open;
  ++query_;
  stamp_[s] = query_;
  g_[s] = 0.0;
  parent_[s] = -1;
  open.emplace(heur(s), s);
  while (!open.empty()) {
    const auto [f, cur] = open.top();
    open.pop();
    const double gcur = g_[cur];
    if (f - heur(cur) > gcur + 1e-6) {
      continue;   // mục cũ trong hàng đợi
    }
    if (cur == g) {
      out.clear();
      for (int i = g; i != -1; i = parent_[i]) {
        out.push_back(i);
      }
      std::reverse(out.begin(), out.end());
      return true;
    }
    const int r = cur / w, c = cur % w;
    for (const auto & d : NB) {
      const int r2 = r + d[0], c2 = c + d[1];
      if (r2 < 0 || c2 < 0 || r2 >= h || c2 >= w) {
        continue;
      }
      const int nxt = img(r2, c2);
      if (!skel_[nxt]) {
        continue;
      }
      const double ng = gcur + ((d[0] != 0 && d[1] != 0) ? M_SQRT2 : 1.0);
      if (stamp_[nxt] != query_ || ng < g_[nxt] - 1e-9) {
        stamp_[nxt] = query_;
        g_[nxt] = ng;
        parent_[nxt] = cur;
        open.emplace(ng + heur(nxt), nxt);
      }
    }
  }
  return false;
}

std::vector<CellPoint> VoronoiPlanner::plan(int sx, int sy, int gx, int gy)
{
  const int h = grid_.h, w = grid_.w;
  std::vector<int> head, tail, mid;
  if (!toSkeleton(h - 1 - sy, sx, head) || !toSkeleton(h - 1 - gy, gx, tail)) {
    return {};
  }
  if (!astar(head.back(), tail.back(), mid)) {
    return {};
  }
  std::vector<int> cells = head;
  cells.insert(cells.end(), mid.begin() + 1, mid.end());
  for (auto it = tail.rbegin() + 1; it != tail.rend(); ++it) {
    cells.push_back(*it);
  }
  std::vector<CellPoint> out;
  out.reserve(cells.size());
  for (int i : cells) {
    out.push_back({static_cast<double>(i % w), static_cast<double>(h - 1 - i / w)});
  }
  return out;
}

}  // namespace hospital_planners

PLUGINLIB_EXPORT_CLASS(hospital_planners::VoronoiPlanner, nav2_core::GlobalPlanner)
