"""Automated tests for CVRP parser, EUC_2D distance, validator, solver, and scenario isolation."""

from __future__ import annotations

import math
import time

import pytest

from cvrp_core import VRPParseError, euc_2d_distance, parse_vrp_text, validate_routes
from cvrp_solver import build_scaled_instance, solve_cvrp


SAMPLE_VRP = """\
NAME : custom_test_case
TYPE : CVRP
DIMENSION : 6
EDGE_WEIGHT_TYPE : EUC_2D
CAPACITY : 15
NODE_COORD_SECTION
10 0 0
20 3 4
30 6 8
40 -3 4
50 0 10
60 5 12
DEMAND_SECTION
10 0
20 5
30 6
40 4
50 7
60 3
DEPOT_SECTION
10
-1
EOF
"""


def test_parse_valid_custom_filename_and_node_ids():
    inst = parse_vrp_text(SAMPLE_VRP, source_name="arbitrary_name_123.vrp")
    assert inst.name == "custom_test_case"
    assert inst.dimension == 6
    assert inst.capacity == 15
    assert inst.depot_id == 10
    assert inst.customer_ids == (20, 30, 40, 50, 60)
    assert inst.demands[10] == 0
    assert inst.coords[60] == (5.0, 12.0)


@pytest.mark.parametrize(
    "bad_vrp",
    [
        "",
        "NAME : bad\nTYPE : TSP\nDIMENSION : 2\nEDGE_WEIGHT_TYPE : EUC_2D\nCAPACITY : 10\n",
        "NAME : bad\nTYPE : CVRP\nDIMENSION : 2\nEDGE_WEIGHT_TYPE : EXPLICIT\nCAPACITY : 10\n",
        "NAME : bad\nTYPE : CVRP\nDIMENSION : 3\nEDGE_WEIGHT_TYPE : EUC_2D\nCAPACITY : 10\nNODE_COORD_SECTION\n1 0 0\n2 1 1\nDEMAND_SECTION\n1 0\n2 5\nDEPOT_SECTION\n1\n-1\nEOF\n",
        "NAME : bad\nTYPE : CVRP\nDIMENSION : 2\nEDGE_WEIGHT_TYPE : EUC_2D\nCAPACITY : 10\nNODE_COORD_SECTION\n1 0 0\n2 1 1\nDEMAND_SECTION\n1 2\n2 5\nDEPOT_SECTION\n1\n-1\nEOF\n",
    ],
)
def test_parse_malformed_or_unsupported_raises(bad_vrp: str):
    with pytest.raises(VRPParseError):
        parse_vrp_text(bad_vrp)


def test_euc_2d_rounding_rule():
    # sqrt(3^2 + 4^2) = 5.0 -> 5
    assert euc_2d_distance(0, 0, 3, 4) == 5
    # sqrt(1^2 + 1^2) = 1.4142... -> floor(1.4142 + 0.5) = 1
    assert euc_2d_distance(0, 0, 1, 1) == 1
    # sqrt(1^2 + 2^2) = 2.2360... -> floor(2.2360 + 0.5) = 2
    assert euc_2d_distance(0, 0, 1, 2) == 2
    # Exact .5 tie: sqrt(3^2 + 4^2) is 5, test (0,0) to (0.5, 0) -> 0.5 -> floor(1.0) = 1
    assert euc_2d_distance(0, 0, 0.5, 0) == 1
    # Verify matches math.floor(math.sqrt(...) + 0.5)
    d = math.floor(math.sqrt((12 - 3) ** 2 + (7 - 1) ** 2) + 0.5)
    assert euc_2d_distance(3, 1, 12, 7) == d


def test_independent_validator_catches_all_infeasibilities():
    inst = parse_vrp_text(SAMPLE_VRP)

    # Valid routes: [10, 20, 30, 40, 10] (load 5+6+4=15) and [10, 50, 60, 10] (load 7+3=10)
    valid = validate_routes(inst, [[10, 20, 30, 40, 10], [10, 50, 60, 10]])
    assert valid.is_valid
    assert valid.errors == []
    assert valid.visited_customers_count == 5

    # Omitted customer (missing 60)
    missing = validate_routes(inst, [[10, 20, 30, 40, 10], [10, 50, 10]])
    assert not missing.is_valid
    assert any("Missing" in e for e in missing.errors)

    # Duplicate customer (20 visited twice)
    dup = validate_routes(inst, [[10, 20, 30, 40, 10], [10, 20, 50, 60, 10]])
    assert not dup.is_valid
    assert any("Duplicate" in e for e in dup.errors)

    # Missing depot end
    no_depot = validate_routes(inst, [[10, 20, 30, 40], [10, 50, 60, 10]])
    assert not no_depot.is_valid
    assert any("start and end at depot" in e for e in no_depot.errors)

    # Overloaded route (load 5+6+7=18 > 15)
    overload = validate_routes(inst, [[10, 20, 30, 50, 10], [10, 40, 60, 10]])
    assert not overload.is_valid
    assert any("exceeds capacity" in e for e in overload.errors)

    # Fleet size violation
    fleet_bad = validate_routes(inst, [[10, 20, 30, 40, 10], [10, 50, 60, 10]], max_vehicles=1)
    assert not fleet_bad.is_valid
    assert any("Fleet size" in e for e in fleet_bad.errors)


def test_solver_seed_42_reproducibility_and_deadline():
    inst = parse_vrp_text(SAMPLE_VRP)
    t0 = time.monotonic()
    res1 = solve_cvrp(inst, time_limit_seconds=1.5, seed=42)
    wall = time.monotonic() - t0
    res2 = solve_cvrp(inst, time_limit_seconds=1.5, seed=42)

    assert res1.is_feasible
    assert res1.validation.is_valid
    assert res1.elapsed_seconds <= 2.0
    assert wall <= 2.2
    assert res1.time_to_best_seconds is not None
    assert 0 <= res1.time_to_best_seconds <= res1.elapsed_seconds
    assert res1.routes == res2.routes
    assert res1.total_distance == res2.total_distance


def test_scenario_isolation_and_infeasible_capacity():
    inst = parse_vrp_text(SAMPLE_VRP)
    orig_demands = dict(inst.demands)

    # Scenario with demand scaling does not mutate original instance
    scaled = build_scaled_instance(inst, demand_scale=1.5)
    assert inst.demands == orig_demands
    assert scaled.demands[20] == 7.5

    # Scenario with capacity below max customer demand returns infeasible cleanly
    res_inf = solve_cvrp(inst, time_limit_seconds=1.0, seed=42, capacity_override=5)
    assert not res_inf.is_feasible
    assert res_inf.total_distance is None


def test_progress_callback_preserves_determinism_and_history():
    inst = parse_vrp_text(SAMPLE_VRP)
    snapshots = []
    res_no_cb = solve_cvrp(inst, time_limit_seconds=1.0, seed=42)
    res_with_cb = solve_cvrp(
        inst,
        time_limit_seconds=1.0,
        seed=42,
        progress_callback=snapshots.append,
    )

    assert res_with_cb.is_feasible
    assert res_with_cb.routes == res_no_cb.routes
    assert res_with_cb.total_distance == res_no_cb.total_distance
    assert len(res_with_cb.convergence_history) >= 1
    assert len(snapshots) >= 1
    assert snapshots[-1].best_total_distance == res_with_cb.total_distance

