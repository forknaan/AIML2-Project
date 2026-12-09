"""From-scratch RRT* continuous 2D motion planner and WASD path follower.

Builds collision-free near-optimal paths across Mini-Among Us rooms and
corridors using Karaman & Frazzoli (2011) RRT* with optional threat-weighted
edge costs and pure-pursuit 8-way WASD tracking.

References:
- Karaman & Frazzoli (2011), "Sampling-based Algorithms for Optimal Motion Planning", IJRR 30(7).
- LaValle (1998), "Rapidly-Exploring Random Trees", Tech Report TR 98-11, Iowa State Univ.
- Coulter (1992), "Implementation of the Pure Pursuit Path Tracking Algorithm", CMU-RI-TR-92-01.
- Ericson (2004), *Real-Time Collision Detection*, Morgan Kaufmann (segment-circle intersection).
- Harris et al. (2020), "Array programming with NumPy", Nature 585; see REFERENCES.md.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import time
from typing import Any

import numpy as np

from engine import (
    PLAYER_RADIUS,
    WALKABLE_RECTS,
    is_walkable,
)

ThreatCircle = tuple[float, float, float, float]  # (tx, ty, radius, weight)


@dataclass
class RRTStarResult:
    """Output container returned by `RRTStarPlanner.plan_with_tree`."""

    path: list[tuple[float, float]]
    cost: float
    connected: bool
    tree_nodes: list[tuple[float, float]]
    tree_edges: list[tuple[int, int]]
    iterations: int
    elapsed_ms: float


def _segment_circle_overlap_len(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    cx: float,
    cy: float,
    radius: float,
) -> float:
    """Return length of line segment `A->B` inside `(cx, cy, radius)` (Ericson, 2004)."""
    if radius <= 0.0:
        return 0.0
    dx = bx - ax
    dy = by - ay
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq <= 1e-12:
        return radius if ((ax - cx) ** 2 + (ay - cy) ** 2) < radius * radius else 0.0

    fx = ax - cx
    fy = ay - cy
    b_coef = 2.0 * (fx * dx + fy * dy)
    c_coef = (fx * fx + fy * fy) - (radius * radius)
    disc = b_coef * b_coef - 4.0 * seg_len_sq * c_coef
    if disc <= 0.0:
        return 0.0

    sqrt_disc = math.sqrt(disc)
    inv_2a = 0.5 / seg_len_sq
    t1 = (-b_coef - sqrt_disc) * inv_2a
    t2 = (-b_coef + sqrt_disc) * inv_2a
    t_lo = 0.0 if t1 < 0.0 else t1
    t_hi = 1.0 if t2 > 1.0 else t2
    if t_hi <= t_lo:
        return 0.0
    return (t_hi - t_lo) * math.sqrt(seg_len_sq)


def _point_to_segment_dist(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> float:
    dx = bx - ax
    dy = by - ay
    len_sq = dx * dx + dy * dy
    if len_sq <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * dx + (py - ay) * dy) / len_sq
    t = max(0.0, min(1.0, t))
    proj_x = ax + t * dx
    proj_y = ay + t * dy
    return math.hypot(px - proj_x, py - proj_y)


class RRTStarPlanner:
    """Karaman & Frazzoli (2011) RRT* over 1200x800 C_free extending LaValle (1998) RRT."""

    def __init__(
        self,
        step_size: float = 42.0,
        goal_bias: float = 0.15,
        clearance_margin: float = 4.0,
        collision_step: float = 4.0,
        gamma_rrt: float = 900.0,
        max_near_radius: float = 120.0,
        goal_connect_radius: float = 85.0,
        rewire: bool = True,
    ) -> None:
        self.step_size = float(step_size)
        self.goal_bias = float(goal_bias)
        self.clearance_margin = float(clearance_margin)
        self.collision_step = float(collision_step)
        self.gamma_rrt = float(gamma_rrt)
        self.max_near_radius = float(max_near_radius)
        self.goal_connect_radius = float(goal_connect_radius)
        self.rewire = bool(rewire)
        self._sampler_cache: dict[float, tuple[list[tuple[float, float, float, float]], list[float]]] = {}

    def _get_sampler_rects(
        self, radius: float
    ) -> tuple[list[tuple[float, float, float, float]], list[float]]:
        cached = self._sampler_cache.get(radius)
        if cached is not None:
            return cached
        rects: list[tuple[float, float, float, float]] = []
        cum_areas: list[float] = []
        total = 0.0
        for x1, y1, x2, y2 in WALKABLE_RECTS:
            sx1 = x1 + radius
            sy1 = y1 + radius
            sx2 = x2 - radius
            sy2 = y2 - radius
            if sx2 > sx1 and sy2 > sy1:
                area = (sx2 - sx1) * (sy2 - sy1)
                total += area
                rects.append((sx1, sy1, sx2, sy2))
                cum_areas.append(total)
        res = (rects, cum_areas)
        self._sampler_cache[radius] = res
        return res

    def _sample_free(
        self,
        rng: random.Random,
        goal: tuple[float, float],
        radius: float,
    ) -> tuple[float, float]:
        if rng.random() < self.goal_bias:
            return goal
        rects, cum_areas = self._get_sampler_rects(radius)
        if not rects:
            return goal
        pick = rng.random() * cum_areas[-1]
        lo, hi = 0, len(cum_areas) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cum_areas[mid] < pick:
                lo = mid + 1
            else:
                hi = mid
        sx1, sy1, sx2, sy2 = rects[lo]
        return (sx1 + rng.random() * (sx2 - sx1), sy1 + rng.random() * (sy2 - sy1))

    def is_segment_free(
        self,
        a: tuple[float, float],
        b: tuple[float, float],
        radius: float | None = None,
    ) -> bool:
        """Return True if closed segment `a->b` stays strictly inside `C_free`."""
        rad = PLAYER_RADIUS + self.clearance_margin if radius is None else float(radius)
        ax, ay = a
        bx, by = b
        if not (is_walkable(ax, ay, rad) and is_walkable(bx, by, rad)):
            return False
        dist = math.hypot(bx - ax, by - ay)
        if dist <= 1e-6:
            return True
        n_steps = max(1, int(math.ceil(dist / self.collision_step)))
        inv = 1.0 / n_steps
        dx = bx - ax
        dy = by - ay
        for i in range(1, n_steps):
            t = i * inv
            if not is_walkable(ax + dx * t, ay + dy * t, rad):
                return False
        return True

    def edge_cost(
        self,
        a: tuple[float, float],
        b: tuple[float, float],
        threats: list[ThreatCircle] | None = None,
    ) -> float:
        """Euclidean distance plus optional threat-zone traversal penalty."""
        ax, ay = a
        bx, by = b
        base = math.hypot(bx - ax, by - ay)
        if not threats:
            return base
        penalty = 0.0
        for tx, ty, tr, weight in threats:
            if weight > 0.0 and tr > 0.0:
                penalty += weight * _segment_circle_overlap_len(ax, ay, bx, by, tx, ty, tr)
        return base + penalty

    def _effective_radius(
        self, start: tuple[float, float], goal: tuple[float, float]
    ) -> float:
        r_plan = PLAYER_RADIUS + self.clearance_margin
        if is_walkable(start[0], start[1], r_plan) and is_walkable(goal[0], goal[1], r_plan):
            return r_plan
        return PLAYER_RADIUS

    def plan_with_tree(
        self,
        start: tuple[float, float],
        goal: tuple[float, float],
        threats: list[ThreatCircle] | None = None,
        max_iter: int = 400,
        seed: int | None = None,
        force_tree: bool = False,
    ) -> RRTStarResult:
        """Plan a collision-free path from `start` to `goal` and return full tree data."""
        t0 = time.perf_counter()
        sx, sy = float(start[0]), float(start[1])
        gx, gy = float(goal[0]), float(goal[1])
        start_pt = (sx, sy)
        goal_pt = (gx, gy)
        rad = self._effective_radius(start_pt, goal_pt)
        clean_threats = [
            (float(tx), float(ty), float(tr), float(w))
            for tx, ty, tr, w in (threats or [])
            if float(tr) > 0.0 and float(w) > 0.0
        ]

        # Fast path when unobstructed straight segment has zero threat overlap
        if not force_tree and self.is_segment_free(start_pt, goal_pt, rad):
            direct_cost = self.edge_cost(start_pt, goal_pt, clean_threats)
            if not clean_threats or direct_cost <= math.hypot(gx - sx, gy - sy) + 1e-9:
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                return RRTStarResult(
                    path=[start_pt, goal_pt],
                    cost=round(direct_cost, 3),
                    connected=True,
                    tree_nodes=[start_pt, goal_pt],
                    tree_edges=[(0, 1)],
                    iterations=1,
                    elapsed_ms=elapsed_ms,
                )

        rng = random.Random(seed)
        hard_cap = max(int(max_iter) * 4, int(max_iter) + 120)
        max_nodes = hard_cap + 2
        coords = np.empty((max_nodes, 2), dtype=np.float64)
        costs = np.empty(max_nodes, dtype=np.float64)
        parents = np.full(max_nodes, -1, dtype=np.int32)
        children: list[list[int]] = [[] for _ in range(max_nodes)]

        coords[0, 0] = sx
        coords[0, 1] = sy
        costs[0] = 0.0
        n_nodes = 1
        best_goal_parent = -1
        best_goal_cost = float("inf")
        first_connect_iter: int | None = None

        # Pre-check if start itself is within connect radius of goal
        if math.hypot(gx - sx, gy - sy) <= self.goal_connect_radius and self.is_segment_free(
            start_pt, goal_pt, rad
        ):
            best_goal_parent = 0
            best_goal_cost = self.edge_cost(start_pt, goal_pt, clean_threats)
            first_connect_iter = 0

        def _propagate_cost(root_idx: int, delta: float) -> None:
            stack = list(children[root_idx])
            while stack:
                ch = stack.pop()
                costs[ch] += delta
                if children[ch]:
                    stack.extend(children[ch])

        iters_run = 0
        for it in range(1, hard_cap + 1):
            iters_run = it
            if it > max_iter and best_goal_parent != -1 and first_connect_iter is not None:
                if it - first_connect_iter >= 60:
                    break

            rx, ry = self._sample_free(rng, goal_pt, rad)

            # Nearest neighbor in tree
            pts = coords[:n_nodes]
            diffs_x = pts[:, 0] - rx
            diffs_y = pts[:, 1] - ry
            d2 = diffs_x * diffs_x + diffs_y * diffs_y
            nearest_idx = int(np.argmin(d2))
            nx0 = float(pts[nearest_idx, 0])
            ny0 = float(pts[nearest_idx, 1])

            # Steer toward x_rand
            dist_rand = math.sqrt(float(d2[nearest_idx]))
            if dist_rand <= 1e-6:
                continue
            if dist_rand > self.step_size:
                scale = self.step_size / dist_rand
                new_x = nx0 + (rx - nx0) * scale
                new_y = ny0 + (ry - ny0) * scale
            else:
                new_x, new_y = rx, ry

            new_pt = (new_x, new_y)
            if not is_walkable(new_x, new_y, rad):
                continue

            # Near set X_near within shrinking RRT* ball
            r_near = min(
                self.gamma_rrt * math.sqrt(math.log(n_nodes + 1.0) / (n_nodes + 1.0)),
                self.max_near_radius,
            )
            r_near = max(r_near, self.step_size * 1.15)
            dx_n = pts[:, 0] - new_x
            dy_n = pts[:, 1] - new_y
            dist_to_new = np.hypot(dx_n, dy_n)
            near_indices = np.flatnonzero(dist_to_new <= r_near)

            # ChooseBestParent using exact Euclidean lower bound to avoid wasted checks
            candidates_set = {nearest_idx}
            candidates_set.update(int(idx) for idx in near_indices)
            ordered = sorted(
                candidates_set,
                key=lambda idx: float(costs[idx] + dist_to_new[idx]),
            )

            best_parent = -1
            best_cost = float("inf")
            for cand_idx in ordered:
                lb_cost = float(costs[cand_idx] + dist_to_new[cand_idx])
                if lb_cost >= best_cost:
                    break
                cand_pt = (float(coords[cand_idx, 0]), float(coords[cand_idx, 1]))
                if not self.is_segment_free(cand_pt, new_pt, rad):
                    continue
                cand_total = float(costs[cand_idx]) + self.edge_cost(
                    cand_pt, new_pt, clean_threats
                )
                if cand_total < best_cost:
                    best_cost = cand_total
                    best_parent = cand_idx

            if best_parent == -1:
                continue

            new_idx = n_nodes
            coords[new_idx, 0] = new_x
            coords[new_idx, 1] = new_y
            costs[new_idx] = best_cost
            parents[new_idx] = best_parent
            children[best_parent].append(new_idx)
            n_nodes += 1

            # Rewire nearby tree nodes
            if self.rewire:
                for near_idx_np in near_indices:
                    near_idx = int(near_idx_np)
                    if near_idx == best_parent or near_idx == 0:
                        continue
                    euclid = float(dist_to_new[near_idx])
                    if best_cost + euclid >= float(costs[near_idx]) - 1e-9:
                        continue
                    near_pt = (float(coords[near_idx, 0]), float(coords[near_idx, 1]))
                    if not self.is_segment_free(new_pt, near_pt, rad):
                        continue
                    rewired_cost = best_cost + self.edge_cost(new_pt, near_pt, clean_threats)
                    if rewired_cost + 1e-9 < float(costs[near_idx]):
                        old_parent = int(parents[near_idx])
                        if old_parent >= 0 and near_idx in children[old_parent]:
                            children[old_parent].remove(near_idx)
                        parents[near_idx] = new_idx
                        children[new_idx].append(near_idx)
                        delta = rewired_cost - float(costs[near_idx])
                        costs[near_idx] = rewired_cost
                        _propagate_cost(near_idx, delta)

            # Check if new node can connect directly to goal
            d_goal = math.hypot(gx - new_x, gy - new_y)
            if d_goal <= self.goal_connect_radius and self.is_segment_free(new_pt, goal_pt, rad):
                g_cost = float(costs[new_idx]) + self.edge_cost(new_pt, goal_pt, clean_threats)
                if g_cost < best_goal_cost:
                    best_goal_cost = g_cost
                    best_goal_parent = new_idx
                    if first_connect_iter is None:
                        first_connect_iter = it

            if n_nodes >= max_nodes - 1:
                break

        # Final scan for best goal connector after all rewires settled
        pts_final = coords[:n_nodes]
        goal_dists = np.hypot(gx - pts_final[:, 0], gy - pts_final[:, 1])
        goal_cands = np.flatnonzero(goal_dists <= max(self.goal_connect_radius, self.step_size * 1.5))
        best_goal_parent = -1
        best_goal_cost = float("inf")
        for idx_np in sorted(goal_cands, key=lambda idx: float(costs[idx] + goal_dists[idx])):
            idx = int(idx_np)
            lb = float(costs[idx] + goal_dists[idx])
            if lb >= best_goal_cost:
                break
            pt = (float(coords[idx, 0]), float(coords[idx, 1]))
            if self.is_segment_free(pt, goal_pt, rad):
                c_total = float(costs[idx]) + self.edge_cost(pt, goal_pt, clean_threats)
                if c_total < best_goal_cost:
                    best_goal_cost = c_total
                    best_goal_parent = idx

        # Reconstruct path (fallback to closest collision-free node if disconnected)
        connected = best_goal_parent != -1
        if connected:
            cur = best_goal_parent
            rev_pts: list[tuple[float, float]] = [goal_pt]
        else:
            cur = int(np.argmin(goal_dists))
            rev_pts = []
            best_goal_cost = float(costs[cur] + goal_dists[cur])

        while cur >= 0:
            rev_pts.append((round(float(coords[cur, 0]), 2), round(float(coords[cur, 1]), 2)))
            cur = int(parents[cur])
        path = list(reversed(rev_pts))

        tree_nodes = [
            (round(float(coords[i, 0]), 1), round(float(coords[i, 1]), 1))
            for i in range(n_nodes)
        ]
        tree_edges = [
            (int(parents[i]), i) for i in range(1, n_nodes) if int(parents[i]) >= 0
        ]
        if connected:
            goal_node_idx = len(tree_nodes)
            tree_nodes.append((round(gx, 1), round(gy, 1)))
            tree_edges.append((int(best_goal_parent), goal_node_idx))

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return RRTStarResult(
            path=path,
            cost=round(float(best_goal_cost), 3),
            connected=connected,
            tree_nodes=tree_nodes,
            tree_edges=tree_edges,
            iterations=iters_run,
            elapsed_ms=elapsed_ms,
        )

    def plan_path(
        self,
        start: tuple[float, float],
        goal: tuple[float, float],
        threats: list[ThreatCircle] | None = None,
        max_iter: int = 400,
        seed: int | None = None,
    ) -> list[tuple[float, float]]:
        """Plan and return a collision-free waypoint path from `start` to `goal`."""
        res = self.plan_with_tree(
            start=start,
            goal=goal,
            threats=threats,
            max_iter=max_iter,
            seed=seed,
            force_tree=False,
        )
        return res.path


class PathFollower:
    """Pure-pursuit 8-way WASD controller (Coulter, 1992) executing RRT* waypoint paths at 10 Hz."""

    def __init__(
        self,
        planner: RRTStarPlanner | None = None,
        waypoint_tol: float = 16.0,
        replan_drift: float = 40.0,
        max_iter: int = 400,
        deadband: float = 6.0,
    ) -> None:
        self.planner = planner or RRTStarPlanner()
        self.waypoint_tol = float(waypoint_tol)
        self.replan_drift = float(replan_drift)
        self.max_iter = int(max_iter)
        self.deadband = float(deadband)

        self.path: list[tuple[float, float]] = []
        self.goal: tuple[float, float] | None = None
        self.threats: list[ThreatCircle] = []
        self.wp_idx: int = 0
        self._last_pos: tuple[float, float] | None = None
        self._stuck_ticks: int = 0
        self._replan_count: int = 0

    def set_goal(
        self,
        start: tuple[float, float],
        goal: tuple[float, float],
        threats: list[ThreatCircle] | None = None,
        seed: int | None = None,
    ) -> None:
        self.goal = (float(goal[0]), float(goal[1]))
        self.threats = list(threats or [])
        self.path = self.planner.plan_path(
            start=start,
            goal=self.goal,
            threats=self.threats,
            max_iter=self.max_iter,
            seed=seed,
        )
        self.wp_idx = 1 if len(self.path) > 1 else 0
        self._last_pos = None
        self._stuck_ticks = 0

    def is_arrived(self, pos: tuple[float, float], tol: float = 20.0) -> bool:
        if self.goal is None:
            return True
        return math.hypot(pos[0] - self.goal[0], pos[1] - self.goal[1]) <= tol

    def step_keys(self, pos: tuple[float, float]) -> dict[str, bool]:
        """Compute 8-way `(w, a, s, d)` booleans for the current position."""
        empty = {"w": False, "a": False, "s": False, "d": False}
        if self.goal is None or not self.path:
            return empty
        if self.is_arrived(pos, tol=self.deadband):
            return empty

        px, py = float(pos[0]), float(pos[1])

        # Replan on excessive drift off the active path segment or prolonged stall
        if self.wp_idx < len(self.path):
            prev_wp = self.path[max(0, self.wp_idx - 1)]
            cur_wp = self.path[self.wp_idx]
            drift = _point_to_segment_dist(px, py, prev_wp[0], prev_wp[1], cur_wp[0], cur_wp[1])
            stalled = False
            if self._last_pos is not None:
                moved = math.hypot(px - self._last_pos[0], py - self._last_pos[1])
                self._stuck_ticks = self._stuck_ticks + 1 if moved < 0.8 else 0
                stalled = self._stuck_ticks >= 6
            if drift > self.replan_drift or stalled:
                self._replan_count += 1
                self.set_goal((px, py), self.goal, threats=self.threats)

        self._last_pos = (px, py)

        # Advance through reached intermediate waypoints
        while self.wp_idx < len(self.path) - 1:
            wx, wy = self.path[self.wp_idx]
            if math.hypot(wx - px, wy - py) <= self.waypoint_tol:
                self.wp_idx += 1
            else:
                break

        tx, ty = self.path[min(self.wp_idx, len(self.path) - 1)]
        dx = tx - px
        dy = ty - py
        return {
            "w": dy < -self.deadband,
            "a": dx < -self.deadband,
            "s": dy > self.deadband,
            "d": dx > self.deadband,
        }
