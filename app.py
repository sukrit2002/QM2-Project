"""Interactive CVRP Vehicle Routing Decision-Support System (Streamlit)."""

from __future__ import annotations

import hashlib
import math
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from cvrp_core import CVRPInstance, VRPParseError, parse_vrp_text
from cvrp_solver import (
    DEFAULT_SEED,
    DEFAULT_TIME_LIMIT_SECONDS,
    SolveResult,
    build_scaled_instance,
    solve_cvrp,
)

st.set_page_config(
    page_title="CVRP Decision-Support System",
    page_icon="🚚",
    layout="wide",
)


def _clear_session_data() -> None:
    """Clear all uploaded instance and solver state for the current session."""
    for key in (
        "upload_signature",
        "vrp_instance",
        "parse_error",
        "benchmark_result",
        "scenario_result",
        "scenario_instance",
    ):
        st.session_state.pop(key, None)


def _build_route_dataframe(instance: CVRPInstance, result: SolveResult) -> pd.DataFrame:
    """Build a vehicle-wise breakdown DataFrame from a SolveResult."""
    rows: list[dict[str, Any]] = []
    cap = result.effective_capacity
    for idx, route in enumerate(result.routes):
        dist_r = (
            result.validation.route_distances[idx]
            if idx < len(result.validation.route_distances)
            else None
        )
        load_r = (
            result.validation.route_loads[idx]
            if idx < len(result.validation.route_loads)
            else None
        )
        util_pct = (load_r / cap * 100.0) if (load_r is not None and cap > 0) else None
        rows.append(
            {
                "Vehicle": f"Route {idx + 1}",
                "Customers": max(0, len(route) - 2),
                "Distance (EUC_2D)": dist_r,
                "Load": load_r,
                "Capacity": cap,
                "Utilization (%)": round(util_pct, 1) if util_pct is not None else None,
                "Visit Sequence": " → ".join(map(str, route)),
            }
        )
    return pd.DataFrame(rows)


def _plot_routes(
    instance: CVRPInstance,
    result: SolveResult,
    selected_routes: list[str] | None = None,
    title: str = "Vehicle Routes & Customer Locations",
) -> go.Figure:
    """Create an interactive Plotly coordinate map of the depot, customers, and routes."""
    fig = go.Figure()
    palette = px.colors.qualitative.Dark24 + px.colors.qualitative.Light24

    # Plot customer nodes as base layer
    cust_x = [instance.coords[cid][0] for cid in instance.customer_ids]
    cust_y = [instance.coords[cid][1] for cid in instance.customer_ids]
    cust_text = [
        f"Customer {cid}<br>Demand: {instance.demands[cid]}<br>Coords: ({instance.coords[cid][0]}, {instance.coords[cid][1]})"
        for cid in instance.customer_ids
    ]
    fig.add_trace(
        go.Scatter(
            x=cust_x,
            y=cust_y,
            mode="markers",
            name="Customers",
            marker=dict(size=6, color="#64748b", opacity=0.65),
            text=cust_text,
            hoverinfo="text",
        )
    )

    # Plot routes
    for idx, route in enumerate(result.routes):
        route_label = f"Route {idx + 1}"
        if selected_routes and route_label not in selected_routes:
            continue
        color = palette[idx % len(palette)]
        rx = [instance.coords[nid][0] for nid in route]
        ry = [instance.coords[nid][1] for nid in route]
        hover_labels = []
        for seq_pos, nid in enumerate(route):
            if nid == instance.depot_id:
                hover_labels.append(f"{route_label} | Depot {nid}")
            else:
                hover_labels.append(
                    f"{route_label} | Stop #{seq_pos}<br>"
                    f"Customer {nid} | Demand: {instance.demands[nid]}"
                )
        dist_r = (
            result.validation.route_distances[idx]
            if idx < len(result.validation.route_distances)
            else "?"
        )
        load_r = (
            result.validation.route_loads[idx]
            if idx < len(result.validation.route_loads)
            else "?"
        )
        fig.add_trace(
            go.Scatter(
                x=rx,
                y=ry,
                mode="lines+markers",
                name=f"{route_label} (d={dist_r}, load={load_r})",
                line=dict(width=2, color=color),
                marker=dict(size=6, color=color),
                text=hover_labels,
                hoverinfo="text",
            )
        )

    # Plot depot on top
    dx, dy = instance.coords[instance.depot_id]
    fig.add_trace(
        go.Scatter(
            x=[dx],
            y=[dy],
            mode="markers",
            name=f"Depot ({instance.depot_id})",
            marker=dict(
                size=14,
                color="#dc2626",
                symbol="star",
                line=dict(width=1.5, color="#ffffff"),
            ),
            text=[f"Depot {instance.depot_id}<br>Coords: ({dx}, {dy})"],
            hoverinfo="text",
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title="X Coordinate",
        yaxis_title="Y Coordinate",
        height=600,
        legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.02),
        margin=dict(l=40, r=40, t=50, b=40),
        hovermode="closest",
    )
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def _render_result_view(
    instance: CVRPInstance,
    result: SolveResult,
    key_prefix: str,
) -> None:
    """Render KPIs, validation status, route map, and vehicle breakdown table."""
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric(
        "Total Integer Distance",
        f"{result.total_distance:,}" if result.total_distance is not None else "N/A",
    )
    col2.metric("Vehicles Used", result.vehicles_used)
    col3.metric("Optimization Time", f"{result.elapsed_seconds:.2f} s")
    col4.metric(
        "Best Feasible Found At",
        f"{result.time_to_best_seconds:.2f} s"
        if result.time_to_best_seconds is not None
        else "N/A",
    )
    col5.metric(
        "Validation Status",
        "FEASIBLE" if result.is_feasible else "INFEASIBLE",
    )

    if result.is_feasible:
        st.success(
            f"**{result.mode_label}** — {result.status_message} "
            f"(Seed: `{result.seed}`, Time Limit: `{result.time_limit_seconds:.1f}s`, "
            f"Iterations: `{result.iterations_completed}`)"
        )
    else:
        st.error(f"**{result.mode_label}** — {result.status_message}")
        if result.validation.errors:
            with st.expander("Validation Details", expanded=True):
                for err in result.validation.errors:
                    st.write(f"- {err}")

    if not result.routes:
        return

    df_routes = _build_route_dataframe(instance, result)
    route_names = df_routes["Vehicle"].tolist()
    selected = st.multiselect(
        "Filter routes on map (leave empty to show all routes)",
        options=route_names,
        default=[],
        key=f"{key_prefix}_route_filter",
    )

    fig = _plot_routes(
        instance,
        result,
        selected_routes=selected if selected else None,
        title=f"{result.mode_label}: {instance.name}",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Vehicle-Wise Route Breakdown")
    st.dataframe(df_routes, use_container_width=True, hide_index=True)

    csv_bytes = df_routes.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Route Breakdown (CSV)",
        data=csv_bytes,
        file_name=f"{instance.name}_{key_prefix}_routes.csv",
        mime="text/csv",
        key=f"{key_prefix}_download_csv",
    )


def main() -> None:
    st.title("Vehicle Routing Decision-Support System (CVRP)")
    st.caption(
        "Interactive Capacitated Vehicle Routing Problem solver, route visualizer, "
        "and operational scenario comparator."
    )

    with st.sidebar:
        st.header("1. Upload CVRP Instance")
        st.info(
            "**Privacy Notice:** Do not upload confidential or personal data to this "
            "public classroom application. Uploaded `.vrp` files are processed strictly "
            "in server memory for your current session only."
        )
        uploaded = st.file_uploader(
            "Choose a compatible `.vrp` file",
            type=["vrp"],
            help="Standard TSPLIB/CVRPLIB single-depot EUC_2D CVRP format.",
        )

        if uploaded is None:
            if "upload_signature" in st.session_state:
                _clear_session_data()
        else:
            raw_bytes = uploaded.getvalue()
            sig = (uploaded.name, len(raw_bytes), hashlib.sha256(raw_bytes).hexdigest())
            if st.session_state.get("upload_signature") != sig:
                _clear_session_data()
                st.session_state["upload_signature"] = sig
                try:
                    text = raw_bytes.decode("utf-8", errors="replace")
                    st.session_state["vrp_instance"] = parse_vrp_text(
                        text, source_name=uploaded.name
                    )
                except VRPParseError as exc:
                    st.session_state["parse_error"] = str(exc)

        instance: CVRPInstance | None = st.session_state.get("vrp_instance")
        parse_error: str | None = st.session_state.get("parse_error")

        if instance is not None:
            total_demand = sum(instance.demands[c] for c in instance.customer_ids)
            min_vehicles = math.ceil(total_demand / instance.capacity)
            st.divider()
            st.subheader("Instance Summary")
            st.write(f"**Name:** {instance.name}")
            st.write(f"**Customers:** {len(instance.customer_ids)}")
            st.write(f"**Depot ID:** {instance.depot_id}")
            st.write(f"**Vehicle Capacity:** {instance.capacity}")
            st.write(f"**Total Demand:** {total_demand}")
            st.write(f"**Min Theoretical Vehicles:** {min_vehicles}")
            st.write(f"**Edge Weight Type:** {instance.edge_weight_type}")

            st.divider()
            st.subheader("2. Default Benchmark Mode")
            st.caption(
                f"Original capacity (`{instance.capacity}`), unrestricted fleet, "
                f"integer `EUC_2D` distance, `{DEFAULT_TIME_LIMIT_SECONDS:.0f}s` limit, "
                f"seed `{DEFAULT_SEED}`."
            )
            if st.button("Run Default Benchmark Mode", type="primary", use_container_width=True):
                with st.spinner("Running Default Benchmark Mode (up to 30 seconds)..."):
                    st.session_state["benchmark_result"] = solve_cvrp(
                        instance,
                        time_limit_seconds=DEFAULT_TIME_LIMIT_SECONDS,
                        seed=DEFAULT_SEED,
                        mode_label="Default Benchmark Mode",
                    )

    if parse_error:
        st.error(f"Could not parse uploaded `.vrp` file: {parse_error}")
        return

    if instance is None:
        st.markdown(
            """
            ### Getting Started
            Upload a compatible `.vrp` file in the sidebar to begin.

            **Supported Format Requirements:**
            - `TYPE : CVRP`
            - `EDGE_WEIGHT_TYPE : EUC_2D`
            - `DIMENSION` and `CAPACITY` headers
            - `NODE_COORD_SECTION`, `DEMAND_SECTION`, and `DEPOT_SECTION` (single depot, demand `0`)
            """
        )
        return

    tab_bench, tab_scenario, tab_method = st.tabs(
        [
            "Default Benchmark Results",
            "Operational Scenario & What-If Analysis",
            "Methodology & Validation Rules",
        ]
    )

    with tab_bench:
        bench_res: SolveResult | None = st.session_state.get("benchmark_result")
        if bench_res is None:
            st.info(
                "Click **Run Default Benchmark Mode** in the sidebar to compute the "
                "baseline CVRP routing plan."
            )
        else:
            _render_result_view(instance, bench_res, key_prefix="benchmark")

    with tab_scenario:
        st.warning(
            "**Scenario Isolation:** Results below reflect modified operational conditions "
            "and are kept strictly separate from Default Benchmark Mode results."
        )
        sc_col1, sc_col2, sc_col3, sc_col4 = st.columns(4)
        with sc_col1:
            cap_override = st.number_input(
                "Vehicle Capacity",
                min_value=1.0,
                value=float(instance.capacity),
                step=10.0,
            )
        with sc_col2:
            demand_scale = st.slider(
                "Demand Multiplier",
                min_value=0.5,
                max_value=2.0,
                value=1.0,
                step=0.05,
            )
        with sc_col3:
            use_fleet_limit = st.checkbox("Enforce Max Fleet Size", value=False)
            max_vehicles = (
                st.number_input("Max Vehicles", min_value=1, value=25, step=1)
                if use_fleet_limit
                else None
            )
        with sc_col4:
            sc_time_limit = st.slider(
                "Time Budget (seconds)",
                min_value=2.0,
                max_value=30.0,
                value=15.0,
                step=1.0,
            )

        if st.button("Run Scenario Analysis", type="primary"):
            with st.spinner("Optimizing operational scenario..."):
                sc_inst = build_scaled_instance(instance, demand_scale=demand_scale)
                st.session_state["scenario_instance"] = sc_inst
                st.session_state["scenario_result"] = solve_cvrp(
                    instance,
                    time_limit_seconds=sc_time_limit,
                    seed=DEFAULT_SEED,
                    capacity_override=cap_override,
                    max_vehicles=int(max_vehicles) if max_vehicles is not None else None,
                    demand_scale=demand_scale,
                    mode_label="Scenario Mode",
                )

        sc_res: SolveResult | None = st.session_state.get("scenario_result")
        sc_inst_stored: CVRPInstance | None = st.session_state.get("scenario_instance")
        bench_res_stored: SolveResult | None = st.session_state.get("benchmark_result")

        if sc_res is not None and sc_inst_stored is not None:
            if bench_res_stored is not None:
                st.subheader("Baseline vs. Scenario Comparison")
                b_utils = (
                    [
                        ld / bench_res_stored.effective_capacity * 100.0
                        for ld in bench_res_stored.validation.route_loads
                    ]
                    if bench_res_stored.validation.route_loads
                    else [0.0]
                )
                s_utils = (
                    [
                        ld / sc_res.effective_capacity * 100.0
                        for ld in sc_res.validation.route_loads
                    ]
                    if sc_res.validation.route_loads
                    else [0.0]
                )
                comp_df = pd.DataFrame(
                    [
                        {
                            "Metric": "Feasibility",
                            "Default Benchmark": "Feasible"
                            if bench_res_stored.is_feasible
                            else "Infeasible",
                            "Scenario": "Feasible" if sc_res.is_feasible else "Infeasible",
                        },
                        {
                            "Metric": "Total Integer Distance",
                            "Default Benchmark": bench_res_stored.total_distance,
                            "Scenario": sc_res.total_distance,
                        },
                        {
                            "Metric": "Vehicles Used",
                            "Default Benchmark": bench_res_stored.vehicles_used,
                            "Scenario": sc_res.vehicles_used,
                        },
                        {
                            "Metric": "Avg Capacity Utilization (%)",
                            "Default Benchmark": round(sum(b_utils) / len(b_utils), 1),
                            "Scenario": round(sum(s_utils) / len(s_utils), 1),
                        },
                        {
                            "Metric": "Effective Capacity",
                            "Default Benchmark": bench_res_stored.effective_capacity,
                            "Scenario": sc_res.effective_capacity,
                        },
                        {
                            "Metric": "Demand Multiplier",
                            "Default Benchmark": "1.00x",
                            "Scenario": f"{sc_res.demand_scale:.2f}x",
                        },
                    ]
                )
                st.dataframe(comp_df, use_container_width=True, hide_index=True)

            _render_result_view(sc_inst_stored, sc_res, key_prefix="scenario")

    with tab_method:
        st.subheader("Calculation Logic & Solver Design")
        st.markdown(
            """
            - **Distance Metric (`EUC_2D`):** Every edge distance between nodes $i$ and $j$ is
              computed as $\\lfloor \\sqrt{(x_i - x_j)^2 + (y_i - y_j)^2} + 0.5 \\rfloor$ and summed
              as integers across all route legs, including both depot legs.
            - **Custom Metaheuristic:** Built from scratch using multi-parameter Clarke-Wright
              Parallel Savings for initial construction, followed by Iterated Ruin-and-Recreate
              (radial and random removal with greedy cheapest insertion) and Granular Local
              Search (intra-route 2-opt, inter-route relocate, and inter-route swap).
            - **Computational Budget:** Every run uses a fresh state and enforces a hard
              monotonic wall-clock deadline (`<= 30.0s`) covering distance-matrix construction,
              construction, local search, and restarts.
            - **Independent Post-Run Validation:** After optimization finishes, an independent
              validator verifies that every customer is visited exactly once, all nonempty
              routes start and end at the designated depot, route loads respect capacity, and
              the reported total distance matches the exact recomputed `EUC_2D` sum.
            """
        )


if __name__ == "__main__":
    main()
