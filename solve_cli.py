"""Reproducible non-browser CLI and importable entry point for the CVRP solver.

Uses the exact same parser, solver, validator, and Default Benchmark Mode settings
as the Streamlit application (app.py).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from cvrp_core import parse_vrp_text
from cvrp_solver import DEFAULT_SEED, DEFAULT_TIME_LIMIT_SECONDS, SolveResult, solve_cvrp


def solve_vrp_file(
    file_path: str | Path,
    *,
    time_limit: float = DEFAULT_TIME_LIMIT_SECONDS,
    seed: int = DEFAULT_SEED,
    capacity_override: int | float | None = None,
    max_vehicles: int | None = None,
    demand_scale: float = 1.0,
) -> SolveResult:
    """Load a .vrp file and solve it with the shared solver and defaults."""
    path = Path(file_path)
    text = path.read_text(encoding="utf-8", errors="replace")
    instance = parse_vrp_text(text, source_name=path.name)
    return solve_cvrp(
        instance,
        time_limit_seconds=time_limit,
        seed=seed,
        capacity_override=capacity_override,
        max_vehicles=max_vehicles,
        demand_scale=demand_scale,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Solve a single-depot EUC_2D CVRP .vrp file using the project solver."
    )
    parser.add_argument("vrp_file", help="Path to a standard CVRP .vrp file.")
    parser.add_argument(
        "--time-limit",
        type=float,
        default=DEFAULT_TIME_LIMIT_SECONDS,
        help=f"Maximum wall-clock seconds (default: {DEFAULT_TIME_LIMIT_SECONDS}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--capacity",
        type=float,
        default=None,
        help="Optional scenario vehicle capacity override.",
    )
    parser.add_argument(
        "--max-vehicles",
        type=int,
        default=None,
        help="Optional scenario maximum fleet size.",
    )
    parser.add_argument(
        "--demand-scale",
        type=float,
        default=1.0,
        help="Optional scenario demand multiplier (default: 1.0).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output full result as JSON.",
    )

    args = parser.parse_args(argv)
    result = solve_vrp_file(
        args.vrp_file,
        time_limit=args.time_limit,
        seed=args.seed,
        capacity_override=args.capacity,
        max_vehicles=args.max_vehicles,
        demand_scale=args.demand_scale,
    )

    if args.json:
        payload = {
            "mode_label": result.mode_label,
            "is_feasible": result.is_feasible,
            "total_distance": result.total_distance,
            "vehicles_used": result.vehicles_used,
            "elapsed_seconds": round(result.elapsed_seconds, 4),
            "time_to_best_seconds": (
                round(result.time_to_best_seconds, 4)
                if result.time_to_best_seconds is not None
                else None
            ),
            "best_found_monotonic": result.best_found_monotonic,
            "seed": result.seed,
            "time_limit_seconds": result.time_limit_seconds,
            "effective_capacity": result.effective_capacity,
            "demand_scale": result.demand_scale,
            "max_vehicles": result.max_vehicles,
            "iterations_completed": result.iterations_completed,
            "validation_errors": result.validation.errors,
            "routes": result.routes,
        }
        print(json.dumps(payload, indent=2))
    else:
        print(f"Mode: {result.mode_label}")
        print(f"Feasible: {result.is_feasible}")
        print(f"Total Integer Distance: {result.total_distance}")
        print(f"Vehicles Used: {result.vehicles_used}")
        print(f"Elapsed Time (s): {result.elapsed_seconds:.4f}")
        print(
            "Time Best Feasible Found (s): "
            + (
                f"{result.time_to_best_seconds:.4f}"
                if result.time_to_best_seconds is not None
                else "N/A"
            )
        )
        print(f"Best Found Monotonic Timestamp: {result.best_found_monotonic}")
        print(f"Iterations Completed: {result.iterations_completed}")
        if result.validation.errors:
            print("Validation Errors:", "; ".join(result.validation.errors))
        print("Routes:")
        for idx, route in enumerate(result.routes, start=1):
            dist_r = result.validation.route_distances[idx - 1] if idx - 1 < len(result.validation.route_distances) else "?"
            load_r = result.validation.route_loads[idx - 1] if idx - 1 < len(result.validation.route_loads) else "?"
            print(f"  Route {idx} (dist={dist_r}, load={load_r}): {' -> '.join(map(str, route))}")

    return 0 if result.is_feasible else 1


if __name__ == "__main__":
    sys.exit(main())
