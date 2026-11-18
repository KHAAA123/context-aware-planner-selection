#include "hospital_planners/grid.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <string>

#include "nav2_costmap_2d/cost_values.hpp"

namespace hospital_planners
{

bool updateGrid(const nav2_costmap_2d::Costmap2D & costmap, Grid & grid)
{
  const int w = static_cast<int>(costmap.getSizeInCellsX());
  const int h = static_cast<int>(costmap.getSizeInCellsY());
  const unsigned char * data = costmap.getCharMap();
  const std::size_t sig = std::hash<std::string>{}(
    std::string(reinterpret_cast<const char *>(data), static_cast<std::size_t>(w) * h));
  if (w == grid.w && h == grid.h && sig == grid.signature && !grid.edt.empty() &&
    costmap.getResolution() == grid.res && costmap.getOriginX() == grid.ox && costmap.getOriginY() == grid.oy)
  {
    return false;
  }
  grid.w = w;
  grid.h = h;
  grid.res = costmap.getResolution();
  grid.ox = costmap.getOriginX();
  grid.oy = costmap.getOriginY();
  grid.signature = sig;
  grid.occ.assign(static_cast<std::size_t>(w) * h, 0);
  for (std::size_t i = 0; i < grid.occ.size(); ++i) {
    grid.occ[i] = (data[i] == nav2_costmap_2d::LETHAL_OBSTACLE || data[i] == nav2_costmap_2d::NO_INFORMATION);
  }
  distanceTransform(grid);
  return true;
}

namespace
{

// Biến đổi bình phương khoảng cách 1 chiều (lower envelope of parabolas).
void dt1d(const std::vector<double> & f, int n, std::vector<double> & d, std::vector<int> & v, std::vector<double> & z)
{
  const double inf = std::numeric_limits<double>::infinity();
  int k = 0;
  v[0] = 0;
  z[0] = -inf;
  z[1] = inf;
  auto meet = [&](int q, int p) {   // hoành độ giao điểm hai parabol gốc q và p
      return ((f[q] + static_cast<double>(q) * q) - (f[p] + static_cast<double>(p) * p)) / (2.0 * q - 2.0 * p);
    };
  for (int q = 1; q < n; ++q) {
    double s = meet(q, v[k]);
    while (s <= z[k]) {       // z[0] = -vô cùng nên dừng muộn nhất ở k = 0 (f hữu hạn)
      --k;
      s = meet(q, v[k]);
    }
    ++k;
    v[k] = q;
    z[k] = s;
    z[k + 1] = inf;
  }
  k = 0;
  for (int q = 0; q < n; ++q) {
    while (z[k + 1] < q) {
      ++k;
    }
    d[q] = static_cast<double>(q - v[k]) * (q - v[k]) + f[v[k]];
  }
}

}  // namespace

void distanceTransform(Grid & g)
{
  const double big = 1e20;   // "vô cùng" hữu hạn để phép trừ không ra NaN
  const int n = std::max(g.w, g.h);
  std::vector<double> sq(static_cast<std::size_t>(g.w) * g.h);
  std::vector<double> f(n), d(n), z(n + 1);
  std::vector<int> v(n);
  for (int my = 0; my < g.h; ++my) {
    for (int mx = 0; mx < g.w; ++mx) {
      f[mx] = g.occ[g.index(mx, my)] ? 0.0 : big;
    }
    dt1d(f, g.w, d, v, z);
    for (int mx = 0; mx < g.w; ++mx) {
      sq[g.index(mx, my)] = d[mx];
    }
  }
  g.edt.assign(sq.size(), 0.0f);
  for (int mx = 0; mx < g.w; ++mx) {
    for (int my = 0; my < g.h; ++my) {
      f[my] = sq[g.index(mx, my)];
    }
    dt1d(f, g.h, d, v, z);
    for (int my = 0; my < g.h; ++my) {
      g.edt[g.index(mx, my)] = static_cast<float>(std::sqrt(d[my]) * g.res);
    }
  }
}

}  // namespace hospital_planners
