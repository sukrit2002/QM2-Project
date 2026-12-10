"""Core CVRP data structures, .vrp parser, EUC_2D distance, and independent validator."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Sequence


class VRPParseError(ValueError):
    """Raised when a .vrp input cannot be parsed or fails structural validation."""


@dataclass(frozen=True)
class CVRPInstance:
    """In-memory representation of a single-depot EUC_2D CVRP instance."""

    name: str
    instance_type: str
    dimension: int
    edge_weight_type: str
    capacity: int | float
    depot_id: int
    node_ids: tuple[int, ...]
    coords: dict[int, tuple[float, float]]
    demands: dict[int, int | float]
    customer_ids: tuple[int, ...]


@dataclass
class ValidationResult:
    """Result of independent post-run feasibility and distance validation."""

    is_valid: bool
    errors: list[str] = field(default_factory=list)
    checked_total_distance: int | None = None
    route_distances: list[int] = field(default_factory=list)
    route_loads: list[int | float] = field(default_factory=list)
    visited_customers_count: int = 0
    expected_customers_count: int = 0


def euc_2d_distance(x1: float, y1: float, x2: float, y2: float) -> int:
    """Compute TSPLIB EUC_2D integer edge distance: floor(sqrt(dx^2 + dy^2) + 0.5)."""
    return math.floor(math.hypot(x1 - x2, y1 - y2) + 0.5)


def _parse_number(token: str) -> int | float:
    """Parse an integer when possible, otherwise float."""
    val = float(token)
    if val.is_integer():
        return int(val)
    return val


def parse_vrp_text(text: str, source_name: str = "uploaded.vrp") -> CVRPInstance:
    """Parse a standard single-depot EUC_2D CVRP .vrp file from an in-memory string."""
    if not text or not text.strip():
        raise VRPParseError("The uploaded .vrp file is empty.")

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    headers: dict[str, str] = {}
    coords: dict[int, tuple[float, float]] = {}
    demands: dict[int, int | float] = {}
    depot_candidates: list[int] = []

    section: str | None = None
    seen_eof = False

    for line_no, line in enumerate(lines, start=1):
        upper = line.upper()
        if upper == "EOF":
            seen_eof = True
            break

        if upper in {"NODE_COORD_SECTION", "DEMAND_SECTION", "DEPOT_SECTION"}:
            section = upper
            continue

        if section is None:
            if ":" in line:
                key, val = line.split(":", 1)
                headers[key.strip().upper()] = val.strip()
            else:
                parts = line.split(None, 1)
                if len(parts) == 2 and parts[0].upper() in {
                    "NAME",
                    "TYPE",
                    "DIMENSION",
                    "EDGE_WEIGHT_TYPE",
                    "CAPACITY",
                    "COMMENT",
                }:
                    headers[parts[0].upper()] = parts[1].strip()
            continue

        if section == "NODE_COORD_SECTION":
            parts = line.split()
            if len(parts) < 3:
                raise VRPParseError(
                    f"Malformed NODE_COORD_SECTION at line {line_no}: expected 'id x y'."
                )
            try:
                node_id = int(parts[0])
                x = float(parts[1])
                y = float(parts[2])
            except ValueError as exc:
                raise VRPParseError(
                    f"Non-numeric coordinate entry at line {line_no}: '{line}'."
                ) from exc
            if node_id in coords:
                raise VRPParseError(f"Duplicate node ID {node_id} in NODE_COORD_SECTION.")
            coords[node_id] = (x, y)

        elif section == "DEMAND_SECTION":
            parts = line.split()
            if len(parts) < 2:
                raise VRPParseError(
                    f"Malformed DEMAND_SECTION at line {line_no}: expected 'id demand'."
                )
            try:
                node_id = int(parts[0])
                demand = _parse_number(parts[1])
            except ValueError as exc:
                raise VRPParseError(
                    f"Non-numeric demand entry at line {line_no}: '{line}'."
                ) from exc
            if demand < 0:
                raise VRPParseError(f"Negative demand ({demand}) for node {node_id}.")
            if node_id in demands:
                raise VRPParseError(f"Duplicate node ID {node_id} in DEMAND_SECTION.")
            demands[node_id] = demand

        elif section == "DEPOT_SECTION":
            for tok in line.split():
                try:
                    val = int(tok)
                except ValueError as exc:
                    raise VRPParseError(
                        f"Non-integer depot ID '{tok}' in DEPOT_SECTION."
                    ) from exc
                if val == -1:
                    section = "AFTER_DEPOT"
                    break
                depot_candidates.append(val)

    # Validate required headers
    instance_type = headers.get("TYPE", "").strip().upper()
    if instance_type != "CVRP":
        raise VRPParseError(
            f"Unsupported or missing TYPE '{instance_type or 'MISSING'}'. Only 'CVRP' is supported."
        )

    edge_weight_type = headers.get("EDGE_WEIGHT_TYPE", "").strip().upper()
    if edge_weight_type != "EUC_2D":
        raise VRPParseError(
            f"Unsupported or missing EDGE_WEIGHT_TYPE '{edge_weight_type or 'MISSING'}'. "
            "Only 'EUC_2D' is supported."
        )

    if "DIMENSION" not in headers:
        raise VRPParseError("Missing required header: DIMENSION.")
    try:
        dimension = int(headers["DIMENSION"])
    except ValueError as exc:
        raise VRPParseError(f"Invalid DIMENSION value: '{headers['DIMENSION']}'.") from exc
    if dimension < 2:
        raise VRPParseError(f"DIMENSION must be at least 2 (got {dimension}).")

    if "CAPACITY" not in headers:
        raise VRPParseError("Missing required header: CAPACITY.")
    try:
        capacity = _parse_number(headers["CAPACITY"])
    except ValueError as exc:
        raise VRPParseError(f"Invalid CAPACITY value: '{headers['CAPACITY']}'.") from exc
    if capacity <= 0:
        raise VRPParseError(f"CAPACITY must be positive (got {capacity}).")

    # Validate sections completeness
    if not coords:
        raise VRPParseError("Missing or empty NODE_COORD_SECTION.")
    if not demands:
        raise VRPParseError("Missing or empty DEMAND_SECTION.")
    if len(coords) != dimension:
        raise VRPParseError(
            f"NODE_COORD_SECTION has {len(coords)} nodes, expected DIMENSION={dimension}."
        )
    if len(demands) != dimension:
        raise VRPParseError(
            f"DEMAND_SECTION has {len(demands)} entries, expected DIMENSION={dimension}."
        )
    if set(coords.keys()) != set(demands.keys()):
        raise VRPParseError("Node IDs in NODE_COORD_SECTION and DEMAND_SECTION do not match.")

    if len(depot_candidates) != 1:
        raise VRPParseError(
            f"DEPOT_SECTION must specify exactly 1 depot (found {len(depot_candidates)})."
        )
    depot_id = depot_candidates[0]
    if depot_id not in coords:
        raise VRPParseError(f"Depot ID {depot_id} is not present in NODE_COORD_SECTION.")
    if demands[depot_id] != 0:
        raise VRPParseError(
            f"Depot {depot_id} must have demand 0 (found {demands[depot_id]})."
        )

    node_ids = tuple(coords.keys())
    customer_ids = tuple(nid for nid in node_ids if nid != depot_id)
    name = headers.get("NAME", "").strip() or source_name

    return CVRPInstance(
        name=name,
        instance_type=instance_type,
        dimension=dimension,
        edge_weight_type=edge_weight_type,
        capacity=capacity,
        depot_id=depot_id,
        node_ids=node_ids,
        coords=coords,
        demands=demands,
        customer_ids=customer_ids,
    )


def validate_routes(
    instance: CVRPInstance,
    routes: Sequence[Sequence[int]],
    capacity_override: int | float | None = None,
    max_vehicles: int | None = None,
) -> ValidationResult:
    """Independently verify route feasibility, coverage, depot legs, capacity, and EUC_2D distance."""
    errors: list[str] = []
    effective_capacity = capacity_override if capacity_override is not None else instance.capacity

    if effective_capacity <= 0:
        errors.append(f"Effective vehicle capacity must be positive (got {effective_capacity}).")

    seen_customers: dict[int, int] = {}
    route_distances: list[int] = []
    route_loads: list[int | float] = []
    total_distance = 0

    for r_idx, route in enumerate(routes, start=1):
        if len(route) == 0:
            errors.append(f"Route {r_idx} is empty; empty routes should not be included.")
            continue
        if len(route) < 3:
            errors.append(
                f"Route {r_idx} has length {len(route)}; a nonempty route must visit at least one customer and start/end at depot {instance.depot_id}."
            )
            continue
        if route[0] != instance.depot_id or route[-1] != instance.depot_id:
            errors.append(
                f"Route {r_idx} must start and end at depot {instance.depot_id} "
                f"(got start={route[0]}, end={route[-1]})."
            )

        # Check all node IDs exist
        unknown_nodes = [nid for nid in route if nid not in instance.coords]
        if unknown_nodes:
            errors.append(f"Route {r_idx} contains unknown node IDs: {unknown_nodes}.")
            continue

        # Check intermediate nodes are customers (not depot) and track coverage
        load: int | float = 0
        for nid in route[1:-1]:
            if nid == instance.depot_id:
                errors.append(f"Route {r_idx} visits depot {instance.depot_id} mid-route.")
            else:
                seen_customers[nid] = seen_customers.get(nid, 0) + 1
                load += instance.demands[nid]

        if load > effective_capacity:
            errors.append(
                f"Route {r_idx} exceeds capacity: load {load} > capacity {effective_capacity}."
            )

        # Recompute exact EUC_2D integer route distance
        r_dist = 0
        for u, v in zip(route[:-1], route[1:]):
            x1, y1 = instance.coords[u]
            x2, y2 = instance.coords[v]
            r_dist += euc_2d_distance(x1, y1, x2, y2)

        route_distances.append(r_dist)
        route_loads.append(load)
        total_distance += r_dist

    expected_set = set(instance.customer_ids)
    visited_set = set(seen_customers.keys())

    missing = sorted(expected_set - visited_set)
    if missing:
        preview = missing[:10]
        suffix = "..." if len(missing) > 10 else ""
        errors.append(f"Missing {len(missing)} customer(s): {preview}{suffix}.")

    duplicates = sorted(cid for cid, cnt in seen_customers.items() if cnt > 1)
    if duplicates:
        preview = duplicates[:10]
        suffix = "..." if len(duplicates) > 10 else ""
        errors.append(f"Duplicate visits to {len(duplicates)} customer(s): {preview}{suffix}.")

    if max_vehicles is not None and len(routes) > max_vehicles:
        errors.append(
            f"Fleet size constraint violated: used {len(routes)} vehicles > max {max_vehicles}."
        )

    return ValidationResult(
        is_valid=len(errors) == 0,
        errors=errors,
        checked_total_distance=total_distance if not any("unknown node IDs" in e for e in errors) else None,
        route_distances=route_distances,
        route_loads=route_loads,
        visited_customers_count=len(visited_set),
        expected_customers_count=len(expected_set),
    )
