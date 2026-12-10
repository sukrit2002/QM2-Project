"""Custom CVRP heuristic/metaheuristic solver (Clarke-Wright + Ruin-and-Recreate + Local Search).

Strictly adheres to MANDATORY_PROJECT_REQUIREMENTS.md:
- No external routing/optimization solvers or precomputed routes.
- Monotonic 30-second (configurable) hard wall-clock deadline covering distance matrix,
  preprocessing, construction, local search, and restarts.
- Fresh start per run (no caching or warm starts across runs).
- Independent post-run validation via cvrp_core.validate_routes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
import time
from typing import Callable, Sequence

import numpy as np

from cvrp_core import CVRPInstance, ValidationResult, validate_routes

DEFAULT_TIME_LIMIT_SECONDS = 30.0
DEFAULT_SEED = 42


@dataclass
class ProgressSnapshot:
    """Lightweight live snapshot emitted during optimization."""

    elapsed_seconds: float
    iterations_completed: int
    best_total_distance: int
    vehicles_used: int
    time_to_best_seconds: float
    best_routes: list[list[int]]
    convergence_history: list[tuple[float, int, int]]


@dataclass
class SolveResult:
    """Complete output of a CVRP solver run."""

    routes: list[list[int]]
    total_distance: int | None
    vehicles_used: int
    elapsed_seconds: float
    time_to_best_seconds: float | None
    best_found_monotonic: float | None
    is_feasible: bool
    validation: ValidationResult
    seed: int
    time_limit_seconds: float
    mode_label: str
    effective_capacity: int | float
    demand_scale: float
    max_vehicles: int | None
    iterations_completed: int
    status_message: str
    convergence_history: list[tuple[float, int, int]] = field(default_factory=list)


def build_scaled_instance(instance: CVRPInstance, demand_scale: float = 1.0) -> CVRPInstance:
    """Return a fresh CVRPInstance with customer demands scaled by demand_scale."""
    if demand_scale == 1.0:
        return instance
    new_demands: dict[int, int | float] = {}
    for nid in instance.node_ids:
        if nid == instance.depot_id:
            new_demands[nid] = 0
        else:
            scaled = round(instance.demands[nid] * demand_scale, 4)
            if float(scaled).is_integer():
                scaled = int(scaled)
            new_demands[nid] = scaled
    return CVRPInstance(
        name=instance.name,
        instance_type=instance.instance_type,
        dimension=instance.dimension,
        edge_weight_type=instance.edge_weight_type,
        capacity=instance.capacity,
        depot_id=instance.depot_id,
        node_ids=instance.node_ids,
        coords=instance.coords,
        demands=new_demands,
        customer_ids=instance.customer_ids,
    )


def _compute_distance_matrix(
    node_ids: Sequence[int], coords: dict[int, tuple[float, float]]
) -> list[list[int]]:
    """Compute full integer EUC_2D distance matrix using floor(hypot(dx, dy) + 0.5)."""
    arr = np.array([coords[nid] for nid in node_ids], dtype=np.float64)
    dx = arr[:, 0:1] - arr[None, :, 0]
    dy = arr[:, 1:2] - arr[None, :, 1]
    mat = np.floor(np.hypot(dx, dy) + 0.5).astype(np.int64)
    return mat.tolist()


def _route_distance(route: list[int], dist: list[list[int]]) -> int:
    """Compute integer distance of a single route (indices including depot at both ends)."""
    total = 0
    for i in range(len(route) - 1):
        total += dist[route[i]][route[i + 1]]
    return total


def _intra_2opt(route: list[int], dist: list[list[int]], deadline: float) -> bool:
    """First-improvement intra-route 2-opt. Returns True if improved."""
    improved_any = False
    n = len(route)
    if n <= 4:
        return False
    improved = True
    while improved:
        if time.monotonic() >= deadline:
            break
        improved = False
        for i in range(1, n - 2):
            a, b = route[i - 1], route[i]
            dab = dist[a][b]
            for j in range(i + 1, n - 1):
                c, d = route[j], route[j + 1]
                if dist[a][c] + dist[b][d] < dab + dist[c][d]:
                    route[i : j + 1] = reversed(route[i : j + 1])
                    improved = True
                    improved_any = True
                    dab = dist[a][route[i]]
                    break
            if improved:
                break
    return improved_any


def _clarke_wright_savings(
    n_nodes: int,
    depot_idx: int,
    customer_indices: list[int],
    demands: list[int | float],
    capacity: int | float,
    dist: list[list[int]],
    lam: float = 1.0,
    noise_rng: random.Random | None = None,
    deadline: float = float("inf"),
) -> list[list[int]]:
    """Constructive parallel Clarke-Wright savings heuristic."""
    # Start with one route per customer: [depot, c, depot]
    routes: dict[int, list[int]] = {}
    route_load: dict[int, int | float] = {}
    cust_route: list[int] = [-1] * n_nodes

    for rid, c in enumerate(customer_indices):
        routes[rid] = [depot_idx, c, depot_idx]
        route_load[rid] = demands[c]
        cust_route[c] = rid

    # Compute savings for all customer pairs
    savings: list[tuple[float, int, int]] = []
    d0 = dist[depot_idx]
    m = len(customer_indices)
    for idx_i in range(m):
        if (idx_i & 31) == 0 and time.monotonic() >= deadline:
            break
        i = customer_indices[idx_i]
        d0i = d0[i]
        di = dist[i]
        for idx_j in range(idx_i + 1, m):
            j = customer_indices[idx_j]
            s = d0i + d0[j] - lam * di[j]
            if noise_rng is not None:
                s *= noise_rng.uniform(0.95, 1.05)
            if s > 0:
                savings.append((s, i, j))

    savings.sort(key=lambda x: x[0], reverse=True)

    for _, i, j in savings:
        if time.monotonic() >= deadline:
            break
        ri = cust_route[i]
        rj = cust_route[j]
        if ri == rj:
            continue
        if route_load[ri] + route_load[rj] > capacity:
            continue

        route_i = routes[ri]
        route_j = routes[rj]

        # Check if i and j are endpoints (adjacent to depot) of their routes
        i_at_end = route_i[-2] == i
        i_at_start = route_i[1] == i
        j_at_start = route_j[1] == j
        j_at_end = route_j[-2] == j

        if not ((i_at_end or i_at_start) and (j_at_start or j_at_end)):
            continue

        if i_at_start:
            route_i.reverse()
        if j_at_end:
            route_j.reverse()

        # Merge route_i [0, ..., i, 0] + route_j [0, j, ..., 0]
        merged = route_i[:-1] + route_j[1:]
        routes[ri] = merged
        route_load[ri] += route_load[rj]
        for node in route_j[1:-1]:
            cust_route[node] = ri
        del routes[rj]
        del route_load[rj]

    return list(routes.values())


def _local_search(
    routes: list[list[int]],
    route_loads: list[int | float],
    demands: list[int | float],
    capacity: int | float,
    dist: list[list[int]],
    neighbors: list[list[int]],
    depot_idx: int,
    deadline: float,
) -> tuple[list[list[int]], list[int | float]]:
    """Granular local search: intra-2opt, relocate (1-0), and swap (1-1)."""
    # Map each customer index -> (route_idx, pos_in_route)
    n_nodes = len(dist)
    cust_loc: list[tuple[int, int]] = [(-1, -1)] * n_nodes

    def update_route_loc(r_idx: int) -> None:
        r = routes[r_idx]
        for pos in range(1, len(r) - 1):
            cust_loc[r[pos]] = (r_idx, pos)

    for r_idx, r in enumerate(routes):
        _intra_2opt(r, dist, deadline)
        update_route_loc(r_idx)

    improved = True
    while improved and time.monotonic() < deadline:
        improved = False

        # 1. Relocate (1-0) using granular neighbors (full sweep per pass)
        for r1_idx in range(len(routes)):
            if time.monotonic() >= deadline:
                break
            r1 = routes[r1_idx]
            pos1 = 1
            while pos1 < len(r1) - 1:
                u = r1[pos1]
                u_dem = demands[u]
                prev_u = r1[pos1 - 1]
                next_u = r1[pos1 + 1]
                rem_gain = dist[prev_u][u] + dist[u][next_u] - dist[prev_u][next_u]

                best_delta = 0
                best_r2 = -1
                best_ins_pos = -1

                checked_targets: set[tuple[int, int]] = set()
                for v in neighbors[u]:
                    r2_idx, pos2 = cust_loc[v]
                    if r2_idx < 0:
                        continue
                    if r2_idx != r1_idx and route_loads[r2_idx] + u_dem > capacity:
                        continue
                    r2 = routes[r2_idx]
                    for ins_pos in (pos2, pos2 + 1):
                        if r2_idx == r1_idx and (ins_pos == pos1 or ins_pos == pos1 + 1):
                            continue
                        key = (r2_idx, ins_pos)
                        if key in checked_targets:
                            continue
                        checked_targets.add(key)
                        a = r2[ins_pos - 1]
                        b = r2[ins_pos]
                        add_cost = dist[a][u] + dist[u][b] - dist[a][b]
                        delta = add_cost - rem_gain
                        if delta < best_delta:
                            best_delta = delta
                            best_r2 = r2_idx
                            best_ins_pos = ins_pos

                if best_delta < 0 and best_r2 >= 0:
                    r2 = routes[best_r2]
                    if best_r2 == r1_idx:
                        r1.pop(pos1)
                        if best_ins_pos > pos1:
                            best_ins_pos -= 1
                        r1.insert(best_ins_pos, u)
                        _intra_2opt(r1, dist, deadline)
                        update_route_loc(r1_idx)
                    else:
                        r1.pop(pos1)
                        r2.insert(best_ins_pos, u)
                        route_loads[r1_idx] -= u_dem
                        route_loads[best_r2] += u_dem
                        _intra_2opt(r1, dist, deadline)
                        _intra_2opt(r2, dist, deadline)
                        update_route_loc(r1_idx)
                        update_route_loc(best_r2)
                    improved = True
                    # Do not increment pos1 because a new element shifted into pos1
                    continue
                pos1 += 1

        if time.monotonic() >= deadline:
            break

        # 2. Swap (1-1) using granular neighbors (full sweep per pass)
        for r1_idx in range(len(routes)):
            if time.monotonic() >= deadline:
                break
            r1 = routes[r1_idx]
            for pos1 in range(1, len(r1) - 1):
                u = r1[pos1]
                u_dem = demands[u]
                a1, b1 = r1[pos1 - 1], r1[pos1 + 1]
                cost_u = dist[a1][u] + dist[u][b1]

                best_delta = 0
                best_r2 = -1
                best_pos2 = -1

                for v in neighbors[u]:
                    r2_idx, pos2 = cust_loc[v]
                    if r2_idx <= r1_idx:
                        continue
                    r2 = routes[r2_idx]
                    v_dem = demands[v]
                    if route_loads[r1_idx] - u_dem + v_dem > capacity:
                        continue
                    if route_loads[r2_idx] - v_dem + u_dem > capacity:
                        continue
                    a2, b2 = r2[pos2 - 1], r2[pos2 + 1]
                    old_cost = cost_u + dist[a2][v] + dist[v][b2]
                    new_cost = (
                        dist[a1][v] + dist[v][b1] + dist[a2][u] + dist[u][b2]
                    )
                    delta = new_cost - old_cost
                    if delta < best_delta:
                        best_delta = delta
                        best_r2 = r2_idx
                        best_pos2 = pos2

                if best_delta < 0 and best_r2 >= 0:
                    r2 = routes[best_r2]
                    v = r2[best_pos2]
                    r1[pos1] = v
                    r2[best_pos2] = u
                    route_loads[r1_idx] += demands[v] - u_dem
                    route_loads[best_r2] += u_dem - demands[v]
                    _intra_2opt(r1, dist, deadline)
                    _intra_2opt(r2, dist, deadline)
                    update_route_loc(r1_idx)
                    update_route_loc(best_r2)
                    improved = True
                    # Refresh a1, b1, cost_u since r1 may have changed
                    if pos1 >= len(r1) - 1:
                        break
                    a1, b1 = r1[pos1 - 1], r1[pos1 + 1]
                    u = r1[pos1]
                    u_dem = demands[u]
                    cost_u = dist[a1][u] + dist[u][b1]

        if time.monotonic() >= deadline:
            break

        # 3. Or-opt (2-node consecutive segment relocate) using granular neighbors
        for r1_idx in range(len(routes)):
            if time.monotonic() >= deadline:
                break
            r1 = routes[r1_idx]
            pos1 = 1
            while pos1 < len(r1) - 2:
                u, w = r1[pos1], r1[pos1 + 1]
                seg_dem = demands[u] + demands[w]
                prev_u, next_w = r1[pos1 - 1], r1[pos1 + 2]
                rem_gain = dist[prev_u][u] + dist[u][w] + dist[w][next_w] - dist[prev_u][next_w]

                best_delta = 0
                best_r2 = -1
                best_ins_pos = -1
                best_rev = False

                checked_targets: set[tuple[int, int]] = set()
                for nb in neighbors[u]:
                    r2_idx, pos2 = cust_loc[nb]
                    if r2_idx < 0 or r2_idx == r1_idx:
                        continue
                    if route_loads[r2_idx] + seg_dem > capacity:
                        continue
                    r2 = routes[r2_idx]
                    for ins_pos in (pos2, pos2 + 1):
                        key = (r2_idx, ins_pos)
                        if key in checked_targets:
                            continue
                        checked_targets.add(key)
                        a, b = r2[ins_pos - 1], r2[ins_pos]
                        dab = dist[a][b]
                        # Forward (u, w)
                        d_fwd = dist[a][u] + dist[u][w] + dist[w][b] - dab - rem_gain
                        if d_fwd < best_delta:
                            best_delta = d_fwd
                            best_r2 = r2_idx
                            best_ins_pos = ins_pos
                            best_rev = False
                        # Reversed (w, u)
                        d_rev = dist[a][w] + dist[w][u] + dist[u][b] - dab - rem_gain
                        if d_rev < best_delta:
                            best_delta = d_rev
                            best_r2 = r2_idx
                            best_ins_pos = ins_pos
                            best_rev = True

                if best_delta < 0 and best_r2 >= 0:
                    r2 = routes[best_r2]
                    del r1[pos1 : pos1 + 2]
                    if best_rev:
                        r2.insert(best_ins_pos, u)
                        r2.insert(best_ins_pos, w)
                    else:
                        r2.insert(best_ins_pos, w)
                        r2.insert(best_ins_pos, u)
                    route_loads[r1_idx] -= seg_dem
                    route_loads[best_r2] += seg_dem
                    _intra_2opt(r1, dist, deadline)
                    _intra_2opt(r2, dist, deadline)
                    update_route_loc(r1_idx)
                    update_route_loc(best_r2)
                    improved = True
                    continue
                pos1 += 1

        if time.monotonic() >= deadline:
            break

        # 4. Inter-route 2-opt* (swap tails between two routes)
        for r1_idx in range(len(routes)):
            if time.monotonic() >= deadline:
                break
            r1 = routes[r1_idx]
            if len(r1) <= 3:
                continue
            # Precompute prefix loads for r1
            pref1: list[int | float] = [0] * len(r1)
            for k in range(1, len(r1) - 1):
                pref1[k] = pref1[k - 1] + demands[r1[k]]

            for pos1 in range(1, len(r1) - 1):
                u = r1[pos1]
                next1 = r1[pos1 + 1]
                cur1 = dist[u][next1]
                p1_load = pref1[pos1]
                t1_load = route_loads[r1_idx] - p1_load

                best_delta = 0
                best_r2 = -1
                best_pos2 = -1
                best_new_l1: int | float = 0
                best_new_l2: int | float = 0

                for v in neighbors[u]:
                    r2_idx, pos2 = cust_loc[v]
                    if r2_idx <= r1_idx:
                        continue
                    r2 = routes[r2_idx]
                    if len(r2) <= 3:
                        continue
                    # Compute prefix load up to pos2 in r2
                    p2_load = sum(demands[r2[k]] for k in range(1, pos2 + 1))
                    t2_load = route_loads[r2_idx] - p2_load
                    new_l1 = p1_load + t2_load
                    new_l2 = p2_load + t1_load
                    if new_l1 > capacity or new_l2 > capacity:
                        continue
                    next2 = r2[pos2 + 1]
                    delta = (dist[u][next2] + dist[v][next1]) - (cur1 + dist[v][next2])
                    if delta < best_delta:
                        best_delta = delta
                        best_r2 = r2_idx
                        best_pos2 = pos2
                        best_new_l1 = new_l1
                        best_new_l2 = new_l2

                if best_delta < 0 and best_r2 >= 0:
                    r2 = routes[best_r2]
                    tail1 = r1[pos1 + 1 :]
                    tail2 = r2[best_pos2 + 1 :]
                    routes[r1_idx] = r1[: pos1 + 1] + tail2
                    routes[best_r2] = r2[: best_pos2 + 1] + tail1
                    route_loads[r1_idx] = best_new_l1
                    route_loads[best_r2] = best_new_l2
                    _intra_2opt(routes[r1_idx], dist, deadline)
                    _intra_2opt(routes[best_r2], dist, deadline)
                    update_route_loc(r1_idx)
                    update_route_loc(best_r2)
                    improved = True
                    break

    # Remove any empty routes [depot, depot]
    nonempty_routes = []
    nonempty_loads = []
    for r, ld in zip(routes, route_loads):
        if len(r) > 2:
            nonempty_routes.append(r)
            nonempty_loads.append(ld)
    return nonempty_routes, nonempty_loads


def _ruin_and_recreate(
    routes: list[list[int]],
    route_loads: list[int | float],
    demands: list[int | float],
    capacity: int | float,
    dist: list[list[int]],
    neighbors: list[list[int]],
    depot_idx: int,
    rng: random.Random,
    max_vehicles: int | None,
    deadline: float,
) -> tuple[list[list[int]], list[int | float]]:
    """Break routes / radial subset and reinsert with Regret-2 or greedy cheapest insertion."""
    all_customers = [c for r in routes for c in r[1:-1]]
    n_cust = len(all_customers)
    if n_cust <= 2:
        return [r[:] for r in routes], route_loads[:]

    q = rng.randint(max(2, min(8, n_cust // 5)), max(4, min(32, n_cust // 3)))
    mode_roll = rng.random()

    if mode_roll < 0.25 and len(routes) >= 2:
        # Route-breaking: remove 1 or 2 routes (biasing toward smaller/under-utilized routes)
        sorted_r = sorted(range(len(routes)), key=lambda i: route_loads[i])
        pick_pool = sorted_r[: max(2, len(sorted_r) // 2)]
        chosen = rng.sample(pick_pool, min(2, len(pick_pool)))
        removed_set: set[int] = set()
        for r_i in chosen:
            removed_set.update(routes[r_i][1:-1])
            if len(removed_set) >= q:
                break
    elif mode_roll < 0.80:
        seed_cust = rng.choice(all_customers)
        if neighbors[seed_cust]:
            pool = [seed_cust] + neighbors[seed_cust]
            removed_set = set(pool[:q])
        else:
            removed_set = set(rng.sample(all_customers, q))
    else:
        removed_set = set(rng.sample(all_customers, q))

    new_routes: list[list[int]] = []
    new_loads: list[int | float] = []
    for r in routes:
        filtered = [depot_idx] + [c for c in r[1:-1] if c not in removed_set] + [depot_idx]
        if len(filtered) > 2:
            new_routes.append(filtered)
            new_loads.append(sum(demands[c] for c in filtered[1:-1]))

    removed = list(removed_set)
    # Use Regret-2 insertion (65% of the time) or randomized greedy insertion (35%)
    if rng.random() < 0.65 and len(removed) <= 45:
        uninserted = set(removed)
        while uninserted:
            best_c = -1
            best_regret = -1.0
            chosen_r_idx = -1
            chosen_pos = -1

            for c in uninserted:
                c_dem = demands[c]
                b1_cost = math.inf
                b1_r = -1
                b1_p = -1
                b2_cost = math.inf

                for r_idx, r in enumerate(new_routes):
                    if new_loads[r_idx] + c_dem > capacity:
                        continue
                    r_best = math.inf
                    r_pos = -1
                    for pos in range(1, len(r)):
                        delta = dist[r[pos - 1]][c] + dist[c][r[pos]] - dist[r[pos - 1]][r[pos]]
                        if delta < r_best:
                            r_best = delta
                            r_pos = pos
                    if r_best < b1_cost:
                        b2_cost = b1_cost
                        b1_cost = r_best
                        b1_r = r_idx
                        b1_p = r_pos
                    elif r_best < b2_cost:
                        b2_cost = r_best

                if b1_r < 0:
                    # Must open a new route for c
                    regret = math.inf
                elif b2_cost == math.inf:
                    regret = 1e9 - b1_cost
                else:
                    regret = b2_cost - b1_cost

                if regret > best_regret or (regret == best_regret and b1_r < 0):
                    best_regret = regret
                    best_c = c
                    chosen_r_idx = b1_r
                    chosen_pos = b1_p

            uninserted.remove(best_c)
            if chosen_r_idx >= 0:
                new_routes[chosen_r_idx].insert(chosen_pos, best_c)
                new_loads[chosen_r_idx] += demands[best_c]
            else:
                new_routes.append([depot_idx, best_c, depot_idx])
                new_loads.append(demands[best_c])
    else:
        rng.shuffle(removed)
        for c in removed:
            c_dem = demands[c]
            best_cost = math.inf
            best_r_idx = -1
            best_pos = -1

            for r_idx, r in enumerate(new_routes):
                if new_loads[r_idx] + c_dem > capacity:
                    continue
                for pos in range(1, len(r)):
                    delta = dist[r[pos - 1]][c] + dist[c][r[pos]] - dist[r[pos - 1]][r[pos]]
                    if delta < best_cost:
                        best_cost = delta
                        best_r_idx = r_idx
                        best_pos = pos

            if best_r_idx >= 0:
                new_routes[best_r_idx].insert(best_pos, c)
                new_loads[best_r_idx] += c_dem
            else:
                new_routes.append([depot_idx, c, depot_idx])
                new_loads.append(c_dem)

    # If max_vehicles is set and exceeded, try to consolidate smallest routes
    if max_vehicles is not None and len(new_routes) > max_vehicles:
        # Sort routes by number of customers ascending and try to empty smallest ones
        order = sorted(range(len(new_routes)), key=lambda idx: len(new_routes[idx]))
        for r_idx in order:
            if len(new_routes) <= max_vehicles or time.monotonic() >= deadline:
                break
            custs = new_routes[r_idx][1:-1]
            # Check if all customers in this route can fit into other routes
            temp_loads = new_loads[:]
            placements: list[tuple[int, int, int]] = []
            can_empty = True
            for c in custs:
                c_dem = demands[c]
                best_t = -1
                best_p = -1
                best_d = math.inf
                for t_idx, tr in enumerate(new_routes):
                    if t_idx == r_idx:
                        continue
                    if temp_loads[t_idx] + c_dem <= capacity:
                        for pos in range(1, len(tr)):
                            delta = dist[tr[pos - 1]][c] + dist[c][tr[pos]] - dist[tr[pos - 1]][tr[pos]]
                            if delta < best_d:
                                best_d = delta
                                best_t = t_idx
                                best_p = pos
                if best_t < 0:
                    can_empty = False
                    break
                placements.append((c, best_t, best_p))
                temp_loads[best_t] += c_dem
            if can_empty:
                for c, t_idx, pos in placements:
                    # Recompute safe position in target route
                    tr = new_routes[t_idx]
                    best_p = 1
                    best_d = math.inf
                    for p in range(1, len(tr)):
                        delta = dist[tr[p - 1]][c] + dist[c][tr[p]] - dist[tr[p - 1]][tr[p]]
                        if delta < best_d:
                            best_d = delta
                            best_p = p
                    tr.insert(best_p, c)
                    new_loads[t_idx] += demands[c]
                new_routes[r_idx] = []
                new_loads[r_idx] = 0
        nonempty = [(r, ld) for r, ld in zip(new_routes, new_loads) if r]
        new_routes = [r for r, _ in nonempty]
        new_loads = [ld for _, ld in nonempty]

    return new_routes, new_loads


def _perturbation_kick(
    routes: list[list[int]],
    route_loads: list[int | float],
    demands: list[int | float],
    capacity: int | float,
    rng: random.Random,
) -> tuple[list[list[int]], list[int | float]]:
    """Apply a feasibility-preserving multi-swap/relocate kick to escape local optima."""
    kicked = [r[:] for r in routes]
    k_loads = route_loads[:]
    if len(kicked) < 2:
        return kicked, k_loads

    for _ in range(rng.randint(3, 6)):
        r1_idx, r2_idx = rng.sample(range(len(kicked)), 2)
        r1, r2 = kicked[r1_idx], kicked[r2_idx]
        if len(r1) <= 2 or len(r2) <= 2:
            continue
        p1 = rng.randint(1, len(r1) - 2)
        p2 = rng.randint(1, len(r2) - 2)
        u, v = r1[p1], r2[p2]
        du, dv = demands[u], demands[v]
        if k_loads[r1_idx] - du + dv <= capacity and k_loads[r2_idx] - dv + du <= capacity:
            r1[p1], r2[p2] = v, u
            k_loads[r1_idx] += dv - du
            k_loads[r2_idx] += du - dv
    return kicked, k_loads


def solve_cvrp(
    instance: CVRPInstance,
    *,
    time_limit_seconds: float = DEFAULT_TIME_LIMIT_SECONDS,
    seed: int = DEFAULT_SEED,
    capacity_override: int | float | None = None,
    max_vehicles: int | None = None,
    demand_scale: float = 1.0,
    mode_label: str | None = None,
    progress_callback: Callable[[ProgressSnapshot], None] | None = None,
) -> SolveResult:
    """Solve CVRP afresh within a monotonic wall-clock deadline and validate the result."""
    start_time = time.monotonic()
    effective_limit = min(float(time_limit_seconds), DEFAULT_TIME_LIMIT_SECONDS)
    if effective_limit <= 0:
        effective_limit = 0.1
    # Leave a small safety margin (0.15s) for final validation/packaging
    deadline = start_time + max(0.05, effective_limit - 0.15)

    effective_instance = build_scaled_instance(instance, demand_scale=demand_scale)
    effective_capacity = (
        capacity_override if capacity_override is not None else effective_instance.capacity
    )
    is_default_mode = (
        capacity_override is None
        and max_vehicles is None
        and demand_scale == 1.0
        and effective_limit == DEFAULT_TIME_LIMIT_SECONDS
        and seed == DEFAULT_SEED
    )
    resolved_mode_label = mode_label or (
        "Default Benchmark Mode" if is_default_mode else "Scenario Mode"
    )

    # Quick infeasibility pre-check: any customer demand > effective_capacity
    over_cap = [
        cid
        for cid in effective_instance.customer_ids
        if effective_instance.demands[cid] > effective_capacity
    ]
    if effective_capacity <= 0 or over_cap:
        elapsed = time.monotonic() - start_time
        msg = (
            f"Infeasible: effective capacity ({effective_capacity}) is non-positive or "
            f"{len(over_cap)} customer(s) exceed vehicle capacity."
        )
        empty_val = validate_routes(
            effective_instance, [], capacity_override=effective_capacity, max_vehicles=max_vehicles
        )
        return SolveResult(
            routes=[],
            total_distance=None,
            vehicles_used=0,
            elapsed_seconds=elapsed,
            time_to_best_seconds=None,
            best_found_monotonic=None,
            is_feasible=False,
            validation=empty_val,
            seed=seed,
            time_limit_seconds=effective_limit,
            mode_label=resolved_mode_label,
            effective_capacity=effective_capacity,
            demand_scale=demand_scale,
            max_vehicles=max_vehicles,
            iterations_completed=0,
            status_message=msg,
        )

    # Index mapping: internal 0..N-1 <-> actual node IDs
    node_ids = effective_instance.node_ids
    id_to_idx = {nid: idx for idx, nid in enumerate(node_ids)}
    depot_idx = id_to_idx[effective_instance.depot_id]
    customer_indices = [id_to_idx[cid] for cid in effective_instance.customer_ids]
    demands_arr = [effective_instance.demands[nid] for nid in node_ids]
    n_nodes = len(node_ids)

    dist = _compute_distance_matrix(node_ids, effective_instance.coords)

    # Granular neighbor lists (nearest 20 customers per customer)
    k_neighbors = min(20, max(1, len(customer_indices) - 1))
    neighbors: list[list[int]] = [[] for _ in range(n_nodes)]
    for u in customer_indices:
        du = dist[u]
        sorted_c = sorted((v for v in customer_indices if v != u), key=lambda v: du[v])
        neighbors[u] = sorted_c[:k_neighbors]

    rng = random.Random(seed)
    best_routes_idx: list[list[int]] | None = None
    best_loads: list[int | float] | None = None
    best_dist = math.inf
    best_found_monotonic: float | None = None
    time_to_best: float | None = None
    convergence_history: list[tuple[float, int, int]] = []
    last_cb_time = start_time
    iterations = 0

    def _emit_snapshot(now: float) -> None:
        nonlocal last_cb_time
        if progress_callback is None or best_routes_idx is None or time_to_best is None:
            return
        last_cb_time = now
        mapped_routes = [[node_ids[i] for i in r] for r in best_routes_idx]
        progress_callback(
            ProgressSnapshot(
                elapsed_seconds=now - start_time,
                iterations_completed=iterations,
                best_total_distance=int(best_dist),
                vehicles_used=len(best_routes_idx),
                time_to_best_seconds=time_to_best,
                best_routes=mapped_routes,
                convergence_history=list(convergence_history),
            )
        )

    def record_candidate(cand_routes: list[list[int]], cand_loads: list[int | float]) -> int:
        nonlocal best_routes_idx, best_loads, best_dist, best_found_monotonic, time_to_best
        n_served = sum(len(r) - 2 for r in cand_routes)
        if n_served != len(customer_indices):
            return math.inf
        if any(ld > effective_capacity for ld in cand_loads):
            return math.inf
        cand_dist = sum(_route_distance(r, dist) for r in cand_routes)
        feasible_fleet = max_vehicles is None or len(cand_routes) <= max_vehicles
        if feasible_fleet and cand_dist < best_dist:
            now = time.monotonic()
            best_dist = cand_dist
            best_routes_idx = [r[:] for r in cand_routes]
            best_loads = cand_loads[:]
            best_found_monotonic = now
            time_to_best = now - start_time
            convergence_history.append((time_to_best, int(best_dist), len(best_routes_idx)))
            if progress_callback is not None and (
                now - last_cb_time >= 0.4 or len(convergence_history) <= 2
            ):
                _emit_snapshot(now)
        return cand_dist

    # Phase 1: Multi-lambda Clarke-Wright construction + Local Search
    lambdas = [1.0, 0.85, 1.15, 1.3]
    current_routes: list[list[int]] = []
    current_loads: list[int | float] = []
    current_dist = math.inf

    for idx_lam, lam in enumerate(lambdas):
        if time.monotonic() >= deadline:
            break
        noise = rng if idx_lam > 0 else None
        cw_routes = _clarke_wright_savings(
            n_nodes=n_nodes,
            depot_idx=depot_idx,
            customer_indices=customer_indices,
            demands=demands_arr,
            capacity=effective_capacity,
            dist=dist,
            lam=lam,
            noise_rng=noise,
            deadline=deadline,
        )
        cw_loads = [sum(demands_arr[c] for c in r[1:-1]) for r in cw_routes]
        cw_routes, cw_loads = _local_search(
            cw_routes, cw_loads, demands_arr, effective_capacity, dist, neighbors, depot_idx, deadline
        )
        d = record_candidate(cw_routes, cw_loads)
        if d < current_dist:
            current_dist = d
            current_routes = [r[:] for r in cw_routes]
            current_loads = cw_loads[:]

    # Phase 2: Iterated Ruin-and-Recreate + Perturbation Kick + Granular Local Search
    no_improve_iters = 0
    last_improve_time = time.monotonic()
    while time.monotonic() < deadline:
        iterations += 1
        prev_best = best_dist
        base_routes = best_routes_idx if (best_routes_idx is not None and iterations % 5 == 0) else current_routes
        base_loads = best_loads if (best_loads is not None and iterations % 5 == 0) else current_loads
        if not base_routes:
            break

        if no_improve_iters > 0 and no_improve_iters % 60 == 0 and best_routes_idx is not None:
            # Strategic perturbation kick from best solution when stuck in local optimum
            cand_routes, cand_loads = _perturbation_kick(
                best_routes_idx, best_loads, demands_arr, effective_capacity, rng
            )
        else:
            cand_routes, cand_loads = _ruin_and_recreate(
                routes=base_routes,
                route_loads=base_loads,
                demands=demands_arr,
                capacity=effective_capacity,
                dist=dist,
                neighbors=neighbors,
                depot_idx=depot_idx,
                rng=rng,
                max_vehicles=max_vehicles,
                deadline=deadline,
            )
        cand_routes, cand_loads = _local_search(
            cand_routes, cand_loads, demands_arr, effective_capacity, dist, neighbors, depot_idx, deadline
        )
        cand_dist = record_candidate(cand_routes, cand_loads)

        if best_dist < prev_best:
            no_improve_iters = 0
            last_improve_time = time.monotonic()
        else:
            no_improve_iters += 1

        # Decaying record-to-record threshold acceptance (1.5% -> 0.4% over time budget)
        progress_ratio = min(1.0, (time.monotonic() - start_time) / max(0.1, effective_limit))
        threshold = 1.015 - 0.011 * progress_ratio
        if cand_dist <= best_dist * threshold:
            current_routes = cand_routes
            current_loads = cand_loads
            current_dist = cand_dist

        now_loop = time.monotonic()
        if progress_callback is not None and (now_loop - last_cb_time >= 0.85):
            _emit_snapshot(now_loop)

        # Early-stop when converged (plateaued for >= 350 iters and >= 4.0s since last improvement)
        if (
            best_routes_idx is not None
            and no_improve_iters >= 350
            and (now_loop - last_improve_time) >= 4.0
        ):
            break

    # Convert best_routes_idx (or fallback current_routes) back to actual node IDs
    final_idx_routes = best_routes_idx if best_routes_idx is not None else current_routes
    final_routes = [[node_ids[i] for i in r] for r in final_idx_routes]

    validation = validate_routes(
        effective_instance,
        final_routes,
        capacity_override=effective_capacity,
        max_vehicles=max_vehicles,
    )
    elapsed_seconds = time.monotonic() - start_time

    if validation.is_valid:
        status_msg = (
            f"Feasible solution found: {len(final_routes)} vehicles, "
            f"total distance {validation.checked_total_distance}."
        )
    else:
        status_msg = (
            "No feasible solution found within the time limit and constraints "
            "(failure to find a solution is not proof of infeasibility). "
            + "; ".join(validation.errors[:3])
        )

    return SolveResult(
        routes=final_routes,
        total_distance=validation.checked_total_distance if validation.is_valid else None,
        vehicles_used=len(final_routes),
        elapsed_seconds=elapsed_seconds,
        time_to_best_seconds=time_to_best if validation.is_valid else None,
        best_found_monotonic=best_found_monotonic if validation.is_valid else None,
        is_feasible=validation.is_valid,
        validation=validation,
        seed=seed,
        time_limit_seconds=effective_limit,
        mode_label=resolved_mode_label,
        effective_capacity=effective_capacity,
        demand_scale=demand_scale,
        max_vehicles=max_vehicles,
        iterations_completed=iterations,
        status_message=status_msg,
        convergence_history=convergence_history if validation.is_valid else [],
    )
