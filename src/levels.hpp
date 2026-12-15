// levels.hpp: dependency levels of the sequential face recurrences (Gauss-Seidel, DIC) and the cell orders
// that execute them level by level.
#pragma once
#include <algorithm>
#include <vector>

namespace gf {

// cells sorted by level (ascending within a level); start[L] .. start[L+1] is level L, levels 0 .. max
inline std::vector<int> levelOrder(const std::vector<int>& level, std::vector<int>& start)
{
    int n = 0;
    for (int v : level) n = std::max(n, v + 1);
    start.assign(n + 1, 0);
    for (int v : level) ++start[v + 1];
    for (int i = 0; i < n; ++i) start[i + 1] += start[i];
    std::vector<int> fill(start.begin(), start.end() - 1), order(level.size());
    for (int c = 0; c < int(level.size()); ++c) order[fill[level[c]]++] = c;
    return order;
}

// forward levels (via lower neighbours, faces ascending) and backward levels (via upper neighbours) of the
// faces l[f] -> u[f] in upper-triangular order
inline void dependencyLevels(int nCells, const std::vector<int>& l, const std::vector<int>& u,
                             std::vector<int>& forward, std::vector<int>& backward)
{
    const int nF = int(l.size());
    forward.assign(nCells, 0); backward.assign(nCells, 0);
    for (int f = 0; f < nF; ++f) forward[u[f]] = std::max(forward[u[f]], forward[l[f]] + 1);
    for (int f = nF - 1; f >= 0; --f) backward[l[f]] = std::max(backward[l[f]], backward[u[f]] + 1);
}

} // namespace gf
