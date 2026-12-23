"""
11 - Graph Search on a Grid: Dijkstra vs A*
============================================

BIG IDEA
  How graph search shows up in robotics:
    1) Discretize the (C-)space into an occupancy grid: each cell = node, free/occupied.
    2) Neighbors = adjacent free cells (8-connected here), edge cost = distance moved
       (+ optional extra cost, e.g. near obstacles = "costmap").
    3) Run shortest path from start cell to goal cell.

  Dijkstra: expand the node with smallest cost-so-far g(n). Explores in all directions (a "blob").
  A*:       expand the node with smallest f(n) = g(n) + h(n), h = estimated cost to goal.
    - h must be ADMISSIBLE (never overestimates, e.g. straight-line distance) -> still optimal.
    - Dijkstra is just A* with h = 0.
    - Weighted A* (f = g + w*h, w > 1): faster, but path may be up to w times longer.

WHY IT MATTERS FOR SELF-DRIVING
  Route planning on road graphs (Dijkstra/A*/contraction hierarchies), grid planning on costmaps,
  and the basis of Hybrid A* (14_hybrid_astar.py) for parking lots. Plain grid A* ignores car
  kinematics -> its paths have sharp corners a car can't follow (fix: smoothing, script 15).

WHAT TO TRY
  HEURISTIC_WEIGHT = 3 (weighted A*). OBSTACLE_COST > 0 to make the path keep away from walls.
"""
import heapq
import numpy as np
import matplotlib.pyplot as plt

HEURISTIC_WEIGHT = 1.0
OBSTACLE_COST = 0.0     # extra cost for cells next to obstacles (a simple "costmap")
START, GOAL = (5, 5), (45, 40)


def make_map():
    g = np.zeros((50, 50), dtype=bool)        # grid[row=y, col=x], True = occupied
    g[10:40, 20] = True
    g[30, 5:20] = True
    g[15, 25:45] = True
    g[25:50, 32] = True
    return g


def near_obstacle(grid):
    padded = np.pad(grid, 1)
    return np.any([padded[1 + dy:51 + dy, 1 + dx:51 + dx]
                   for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=0)


def search(grid, start, goal, use_heuristic):
    near = near_obstacle(grid)
    moves = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0)]
    h = (lambda n: HEURISTIC_WEIGHT * np.hypot(n[0] - goal[0], n[1] - goal[1])) \
        if use_heuristic else (lambda n: 0.0)
    g_cost = {start: 0.0}
    parent = {start: None}
    open_heap = [(h(start), start)]           # priority queue ordered by f = g + h
    closed = set()
    while open_heap:
        _, node = heapq.heappop(open_heap)
        if node in closed:
            continue
        closed.add(node)
        if node == goal:
            break
        for dx, dy in moves:
            nb = (node[0] + dx, node[1] + dy)
            if not (0 <= nb[0] < 50 and 0 <= nb[1] < 50) or grid[nb[1], nb[0]]:
                continue
            step = np.hypot(dx, dy) + OBSTACLE_COST * near[nb[1], nb[0]]
            new_g = g_cost[node] + step
            if new_g < g_cost.get(nb, np.inf):    # found a cheaper way to nb
                g_cost[nb] = new_g
                parent[nb] = node
                heapq.heappush(open_heap, (new_g + h(nb), nb))
    path, n = [], goal
    while n is not None:
        path.append(n)
        n = parent.get(n)
    return path[::-1], closed, g_cost.get(goal, np.inf)


def main():
    grid = make_map()
    fig, axs = plt.subplots(1, 2, figsize=(12, 6))
    for ax, (name, use_h) in zip(axs, [("Dijkstra", False), ("A*", True)]):
        path, explored, cost = search(grid, START, GOAL, use_h)
        print(f"{name:9s} explored {len(explored):5d} cells, path cost {cost:.2f}")
        ax.imshow(grid, cmap="Greys", origin="lower")
        ex = np.array(list(explored))
        ax.plot(ex[:, 0], ex[:, 1], "s", color="lightblue", ms=3, label="explored")
        p = np.array(path)
        ax.plot(p[:, 0], p[:, 1], "r-", lw=2, label="path")
        ax.plot(*START, "go", ms=10); ax.plot(*GOAL, "m*", ms=15)
        ax.set_title(f"{name}: {len(explored)} cells explored, cost {cost:.1f}")
        ax.legend(loc="lower right")
    print("Same optimal cost, A* explores far fewer cells because h(n) points it toward the goal.")
    fig.tight_layout()
    if plt.get_backend().lower() == "agg":
        fig.savefig(__file__.replace(".py", ".png"), dpi=80)
    else:
        plt.show()


if __name__ == "__main__":
    main()
