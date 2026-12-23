"""
12 - Sampling-Based Planning: RRT, RRT*, PRM
=============================================

BIG IDEA
  Grids blow up in high dimensions: 100 cells per axis ^ 6 joints = 10^12 cells. Instead, SAMPLE
  random configurations and only check collisions at those samples (+ the straight edges between).

  RRT (Rapidly-exploring Random Tree) - single query, grows a tree from the start:
    loop: pick random point -> find nearest tree node -> step toward it (max STEP) ->
          if the edge is collision-free, add it. Stop when near the goal.
    + fast, explores big open space quickly ("Voronoi bias")
    - path is jagged and NOT optimal (never improves)
  RRT* - same, plus two tweaks when adding a node:
    1) choose the best parent among nearby nodes (lowest cost-from-start)
    2) REWIRE: nearby nodes switch to the new node as parent if that's cheaper
    -> converges to the optimal path as samples -> infinity ("asymptotically optimal").
  PRM (Probabilistic Roadmap) - multi-query:
    sample N free points, connect each to its k nearest neighbors (collision-free edges)
    -> a graph. Then just run Dijkstra/A* (script 11) for ANY start/goal. Great when the map
    is static and you plan many times (e.g. a factory arm).
  "Probabilistically complete": if a path exists, the chance of finding it -> 1 with more samples.

WHY IT MATTERS FOR SELF-DRIVING
  Less common on-road (lattice/optimization planners dominate) but used in unstructured spaces
  (parking, off-road) and for arms. Interview staple: "RRT vs RRT* vs A*? when would you use each?"

WHAT TO TRY
  N_ITERS = 300 vs 3000. Change STEP. Set SEED to get different trees.
"""
import numpy as np
import matplotlib.pyplot as plt

SEED = 1
N_ITERS = 1500
STEP = 0.5
GOAL_BIAS = 0.05            # fraction of samples that are just "the goal"
REWIRE_RADIUS = 1.5
PRM_N, PRM_K = 250, 10
START, GOAL = np.array([1.0, 1.0]), np.array([9.0, 9.0])
CIRCLES = [(3, 3, 1.2), (6, 6, 1.5), (3, 7.5, 1.0), (7.5, 2.5, 1.0), (5, 4.5, 0.6)]


def is_free(p):
    return all(np.hypot(p[0] - cx, p[1] - cy) > r for cx, cy, r in CIRCLES)


def edge_free(a, b, res=0.05):
    n = max(2, int(np.linalg.norm(b - a) / res))
    return all(is_free(a + t * (b - a)) for t in np.linspace(0, 1, n))


def rrt(rng, star):
    nodes, parent, cost = [START], [-1], [0.0]
    goal_idx = None
    for _ in range(N_ITERS):
        sample = GOAL if rng.random() < GOAL_BIAS else rng.uniform(0, 10, 2)
        pts = np.array(nodes)
        near_i = int(np.argmin(np.linalg.norm(pts - sample, axis=1)))
        d = sample - pts[near_i]
        new = pts[near_i] + d * min(1.0, STEP / (np.linalg.norm(d) + 1e-9))
        if not is_free(new) or not edge_free(pts[near_i], new):
            continue
        best_parent, best_cost = near_i, cost[near_i] + np.linalg.norm(new - pts[near_i])
        neighbors = []
        if star:  # 1) choose the cheapest parent nearby
            neighbors = [i for i in np.where(np.linalg.norm(pts - new, axis=1) < REWIRE_RADIUS)[0]
                         if edge_free(pts[i], new)]
            for i in neighbors:
                c = cost[i] + np.linalg.norm(new - pts[i])
                if c < best_cost:
                    best_parent, best_cost = i, c
        nodes.append(new); parent.append(best_parent); cost.append(best_cost)
        new_i = len(nodes) - 1
        # (simplification: a rewired node's descendants keep stale costs; real RRT* propagates)
        for i in neighbors:  # 2) rewire: neighbors go through the new node if cheaper
            c = best_cost + np.linalg.norm(pts[i] - new)
            if c < cost[i]:
                parent[i], cost[i] = new_i, c
        if np.linalg.norm(new - GOAL) < STEP and (goal_idx is None or star):
            if goal_idx is None or best_cost < cost[goal_idx]:
                goal_idx = new_i
            if not star:
                break   # plain RRT stops at first solution
    if star and goal_idx is not None:  # cost may have improved by rewiring; pick the best
        near_goal = [i for i, p in enumerate(nodes) if np.linalg.norm(p - GOAL) < STEP]
        goal_idx = min(near_goal, key=lambda i: cost[i])
    return np.array(nodes), parent, goal_idx, cost


def extract(nodes, parent, idx):
    path = []
    while idx != -1:
        path.append(nodes[idx]); idx = parent[idx]
    return np.array(path[::-1] + [GOAL])


def prm(rng):
    pts = [START, GOAL]
    while len(pts) < PRM_N:
        p = rng.uniform(0, 10, 2)
        if is_free(p):
            pts.append(p)
    pts = np.array(pts)
    edges = {i: [] for i in range(len(pts))}
    for i, p in enumerate(pts):
        for j in np.argsort(np.linalg.norm(pts - p, axis=1))[1:PRM_K + 1]:
            if edge_free(p, pts[j]):
                w = np.linalg.norm(p - pts[j])
                edges[i].append((j, w)); edges[j].append((i, w))
    # Dijkstra on the roadmap from node 0 (START) to node 1 (GOAL)
    dist, prev, todo = {0: 0.0}, {0: -1}, {0}
    while todo:
        u = min(todo, key=dist.get); todo.remove(u)
        if u == 1:
            break
        for v, w in edges[u]:
            if dist[u] + w < dist.get(v, np.inf):
                dist[v], prev[v] = dist[u] + w, u; todo.add(v)
    path, n = [], 1
    while n in prev and n != -1:
        path.append(pts[n]); n = prev[n]
    return pts, edges, np.array(path[::-1]), dist.get(1, np.inf)


def main():
    fig, axs = plt.subplots(1, 3, figsize=(17, 6))
    for ax, star in zip(axs[:2], [False, True]):
        nodes, parent, gi, cost = rrt(np.random.default_rng(SEED), star)
        for i, p in enumerate(parent):
            if p >= 0:
                ax.plot(*zip(nodes[i], nodes[p]), color="lightblue", lw=0.6)
        name = "RRT*" if star else "RRT"
        if gi is not None:
            path = extract(nodes, parent, gi)
            length = np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1))
            ax.plot(path[:, 0], path[:, 1], "r-", lw=2)
            print(f"{name:5s}: {len(nodes):4d} nodes, path length {length:.2f}")
            ax.set_title(f"{name}: path length {length:.2f}")
        else:
            print(f"{name}: no path found")
    pts, edges, path, length = prm(np.random.default_rng(SEED))
    for i, nbrs in edges.items():
        for j, _ in nbrs:
            axs[2].plot(*zip(pts[i], pts[j]), color="lightgreen", lw=0.4)
    axs[2].plot(pts[:, 0], pts[:, 1], "k.", ms=2)
    if len(path):
        axs[2].plot(path[:, 0], path[:, 1], "r-", lw=2)
    print(f"PRM  : {len(pts)} samples, path length {length:.2f} (straight-line: {np.linalg.norm(GOAL-START):.2f})")
    axs[2].set_title(f"PRM roadmap + Dijkstra: length {length:.2f}")
    for ax in axs:
        for cx, cy, r in CIRCLES:
            ax.add_patch(plt.Circle((cx, cy), r, color="k"))
        ax.plot(*START, "go", ms=10); ax.plot(*GOAL, "m*", ms=15)
        ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_aspect("equal")
    fig.tight_layout()
    if plt.get_backend().lower() == "agg":
        fig.savefig(__file__.replace(".py", ".png"), dpi=80)
    else:
        plt.show()


if __name__ == "__main__":
    main()
