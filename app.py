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
    ProgressSnapshot,
    SolveResult,
    build_scaled_instance,
    solve_cvrp,
)

st.set_page_config(
    page_title="CVRP Decision-Support System",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_custom_css() -> None:
    """Inject cohesive executive styling for cards, badges, and layout."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        .hero-card {
            background: linear-gradient(135deg, #0F4C81 0%, #1E3A5F 100%);
            color: #FFFFFF;
            padding: 1.5rem 1.8rem;
            border-radius: 14px;
            margin-bottom: 1.25rem;
            box-shadow: 0 6px 20px rgba(15, 76, 129, 0.16);
        }
        .hero-title {
            font-size: 1.65rem;
            font-weight: 700;
            margin: 0 0 0.35rem 0;
            letter-spacing: -0.01em;
        }
        .hero-sub {
            font-size: 0.96rem;
            color: #E2E8F0;
            margin: 0;
        }
        [data-testid="stMetric"] {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.85rem 1rem;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.82rem;
            font-weight: 600;
            color: #475569;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.5rem;
            font-weight: 700;
            color: #0F172A;
        }
        .badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            align-items: center;
            margin: 0.35rem 0 0.9rem 0;
        }
        .pill {
            display: inline-block;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.02em;
        }
        .pill-feasible {
            background-color: #DCFCE7;
            color: #166534;
            border: 1px solid #86EFAC;
        }
        .pill-infeasible {
            background-color: #FEE2E2;
            color: #991B1B;
            border: 1px solid #FCA5A5;
        }
        .pill-benchmark {
            background-color: #DBEAFE;
            color: #1E40AF;
            border: 1px solid #93C5FD;
        }
        .pill-scenario {
            background-color: #FEF3C7;
            color: #92400E;
            border: 1px solid #FCD34D;
        }
        .pill-meta {
            background-color: #F1F5F9;
            color: #334155;
            border: 1px solid #CBD5E1;
            font-weight: 600;
        }
        .step-card {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #0F4C81;
            border-radius: 12px;
            padding: 1.15rem 1.2rem;
            height: 100%;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
        }
        .step-num {
            font-size: 0.75rem;
            font-weight: 700;
            text-transform: uppercase;
            color: #0F4C81;
            margin-bottom: 0.25rem;
        }
        .step-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 0.4rem;
        }
        .step-desc {
            font-size: 0.88rem;
            color: #475569;
            margin: 0;
            line-height: 1.45;
        }
        .sidebar-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 0.45rem;
            margin-top: 0.4rem;
        }
        .sidebar-kv {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 0.45rem 0.6rem;
        }
        .sidebar-k {
            font-size: 0.70rem;
            color: #64748B;
            text-transform: uppercase;
            font-weight: 600;
        }
        .sidebar-v {
            font-size: 0.92rem;
            color: #0F172A;
            font-weight: 700;
        }
        .inspector-card {
            background: #F8FAFC;
            border: 1px solid #CBD5E1;
            border-radius: 12px;
            padding: 1rem 1.2rem;
            margin-top: 0.5rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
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
        "run_benchmark_now",
    ):
        st.session_state.pop(key, None)


def _plot_prepared_nodes(instance: CVRPInstance) -> go.Figure:
    """Plot the parsed depot and customer nodes immediately upon upload."""
    fig = go.Figure()
    demands = [instance.demands[c] for c in instance.customer_ids]
    max_dem = max(demands, default=1) or 1
    sizes = [6 + 10 * (d / max_dem) for d in demands]
    cx = [instance.coords[c][0] for c in instance.customer_ids]
    cy = [instance.coords[c][1] for c in instance.customer_ids]
    hover = [
        f"<b>Customer {c}</b><br>Demand: {instance.demands[c]}<br>"
        f"Coords: ({instance.coords[c][0]}, {instance.coords[c][1]})"
        for c in instance.customer_ids
    ]
    fig.add_trace(
        go.Scatter(
            x=cx,
            y=cy,
            mode="markers",
            name="Customers (sized & colored by demand)",
            marker=dict(
                size=sizes,
                color=demands,
                colorscale="Blues",
                showscale=True,
                colorbar=dict(title="Demand", thickness=12),
                line=dict(width=0.6, color="#1E3A5F"),
                opacity=0.85,
            ),
            text=hover,
            hoverinfo="text",
        )
    )
    dx, dy = instance.coords[instance.depot_id]
    fig.add_trace(
        go.Scatter(
            x=[dx],
            y=[dy],
            mode="markers",
            marker=dict(size=24, color="rgba(220, 38, 38, 0.20)"),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[dx],
            y=[dy],
            mode="markers",
            name=f"Central Depot ({instance.depot_id})",
            marker=dict(
                size=16,
                color="#DC2626",
                symbol="star",
                line=dict(width=1.5, color="#FFFFFF"),
            ),
            text=[f"<b>Depot {instance.depot_id}</b><br>Coords: ({dx}, {dy})"],
            hoverinfo="text",
        )
    )
    fig.update_layout(
        title=dict(
            text=f"Prepared Network Nodes — {instance.name} ({len(instance.customer_ids)} Customers + Depot)",
            font=dict(size=15, color="#0F172A"),
        ),
        xaxis=dict(title="X Coordinate", gridcolor="#E2E8F0"),
        yaxis=dict(title="Y Coordinate", gridcolor="#E2E8F0"),
        plot_bgcolor="#F8FAFC",
        paper_bgcolor="#FFFFFF",
        height=500,
        margin=dict(l=40, r=40, t=50, b=40),
        hovermode="closest",
    )
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def _plot_live_routes(
    instance: CVRPInstance,
    routes: list[list[int]],
    best_dist: int,
    elapsed_s: float,
) -> go.Figure:
    """Lightweight live Plotly map of routes connecting nodes during optimization."""
    fig = go.Figure()
    palette = px.colors.qualitative.Bold + px.colors.qualitative.Safe
    for idx, route in enumerate(routes):
        color = palette[idx % len(palette)]
        rx = [instance.coords[nid][0] for nid in route]
        ry = [instance.coords[nid][1] for nid in route]
        fig.add_trace(
            go.Scatter(
                x=rx,
                y=ry,
                mode="lines+markers",
                line=dict(width=1.8, color=color),
                marker=dict(size=5, color=color),
                showlegend=False,
                hoverinfo="skip",
            )
        )
    dx, dy = instance.coords[instance.depot_id]
    fig.add_trace(
        go.Scatter(
            x=[dx],
            y=[dy],
            mode="markers",
            marker=dict(size=14, color="#DC2626", symbol="star", line=dict(width=1.2, color="#FFFFFF")),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.update_layout(
        title=dict(
            text=f"Live Route Connections — Best Distance: {best_dist:,} ({len(routes)} vehicles @ {elapsed_s:.1f}s)",
            font=dict(size=14, color="#0F172A"),
        ),
        xaxis=dict(title="X Coordinate", gridcolor="#E2E8F0"),
        yaxis=dict(title="Y Coordinate", gridcolor="#E2E8F0"),
        plot_bgcolor="#F8FAFC",
        paper_bgcolor="#FFFFFF",
        height=440,
        margin=dict(l=30, r=20, t=45, b=30),
    )
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def _plot_convergence_history(
    history: list[tuple[float, int, int]],
    title: str = "How the Best Solution Was Found (Convergence)",
    height: int = 340,
) -> go.Figure:
    """Plot best feasible total integer distance vs. elapsed wall-clock time."""
    if not history:
        return go.Figure()
    times = [h[0] for h in history]
    dists = [h[1] for h in history]
    vehs = [h[2] for h in history]
    fig = go.Figure(
        go.Scatter(
            x=times,
            y=dists,
            mode="lines+markers",
            line=dict(color="#0F4C81", width=2.5, shape="hv"),
            marker=dict(size=7, color="#059669", line=dict(width=1, color="#FFFFFF")),
            text=[f"Elapsed: {t:.2f}s<br>Distance: {d:,}<br>Vehicles: {v}" for t, d, v in history],
            hoverinfo="text",
            name="Best Feasible Distance",
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#0F172A")),
        xaxis=dict(title="Elapsed Optimization Time (s)", gridcolor="#E2E8F0"),
        yaxis=dict(title="Best Total Integer Distance", gridcolor="#E2E8F0"),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        height=height,
        margin=dict(l=30, r=20, t=45, b=35),
    )
    return fig


def _run_with_live_stream(
    instance: CVRPInstance,
    *,
    time_limit_seconds: float,
    seed: int,
    capacity_override: int | float | None = None,
    max_vehicles: int | None = None,
    demand_scale: float = 1.0,
    mode_label: str = "Default Benchmark Mode",
) -> SolveResult:
    """Execute solve_cvrp while streaming live route connections and convergence to the UI."""
    live_box = st.empty()
    with live_box.container():
        st.subheader(f"Live Optimization Stream — {mode_label}")
        prog_bar = st.progress(0.0, text="Constructing initial routes and searching...")
        kpi_slot = st.empty()
        col_map, col_conv = st.columns([1.35, 1.0])
        map_slot = col_map.empty()
        conv_slot = col_conv.empty()

        def on_progress(snap: ProgressSnapshot) -> None:
            pct = min(1.0, snap.elapsed_seconds / max(0.1, time_limit_seconds))
            prog_bar.progress(
                pct,
                text=f"Searching... {snap.elapsed_seconds:.1f}s / {time_limit_seconds:.0f}s | Best Distance: {snap.best_total_distance:,}",
            )
            with kpi_slot.container():
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Current Best Distance", f"{snap.best_total_distance:,}")
                k2.metric("Vehicles Used", snap.vehicles_used)
                k3.metric("Elapsed / Limit", f"{snap.elapsed_seconds:.1f}s / {time_limit_seconds:.0f}s")
                k4.metric("Iterations", f"{snap.iterations_completed:,}")

            map_slot.plotly_chart(
                _plot_live_routes(instance, snap.best_routes, snap.best_total_distance, snap.elapsed_seconds),
                use_container_width=True,
                key=f"live_map_{snap.iterations_completed}_{snap.best_total_distance}",
            )
            conv_slot.plotly_chart(
                _plot_convergence_history(
                    snap.convergence_history,
                    title="Live Convergence (Best Distance vs. Time)",
                    height=440,
                ),
                use_container_width=True,
                key=f"live_conv_{snap.iterations_completed}_{snap.best_total_distance}",
            )

        result = solve_cvrp(
            instance,
            time_limit_seconds=time_limit_seconds,
            seed=seed,
            capacity_override=capacity_override,
            max_vehicles=max_vehicles,
            demand_scale=demand_scale,
            mode_label=mode_label,
            progress_callback=on_progress,
        )
    live_box.empty()
    return result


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
                "Utilization (%)": round(util_pct, 1) if util_pct is not None else 0.0,
                "Visit Sequence": " → ".join(map(str, route)),
            }
        )
    return pd.DataFrame(rows)


def _plot_routes(
    instance: CVRPInstance,
    result: SolveResult,
    selected_routes: list[str] | None = None,
    scale_by_demand: bool = False,
    show_arrows: bool = False,
    title: str = "Vehicle Routes & Customer Locations",
) -> go.Figure:
    """Create an executive Plotly coordinate map of the depot, customers, and routes."""
    fig = go.Figure()
    palette = (
        px.colors.qualitative.Bold
        + px.colors.qualitative.Safe
        + px.colors.qualitative.Dark24
    )

    max_dem = max((instance.demands[c] for c in instance.customer_ids), default=1) or 1

    cust_x = [instance.coords[cid][0] for cid in instance.customer_ids]
    cust_y = [instance.coords[cid][1] for cid in instance.customer_ids]
    cust_sizes = (
        [5 + 10 * (instance.demands[cid] / max_dem) for cid in instance.customer_ids]
        if scale_by_demand
        else 6
    )
    cust_text = [
        f"<b>Customer {cid}</b><br>Demand: {instance.demands[cid]}<br>"
        f"Coords: ({instance.coords[cid][0]}, {instance.coords[cid][1]})"
        for cid in instance.customer_ids
    ]
    fig.add_trace(
        go.Scatter(
            x=cust_x,
            y=cust_y,
            mode="markers",
            name="All Customers",
            marker=dict(size=cust_sizes, color="#94A3B8", opacity=0.45),
            text=cust_text,
            hoverinfo="text",
        )
    )

    annotations: list[dict[str, Any]] = []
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
                hover_labels.append(f"<b>{route_label}</b><br>Depot {nid}")
            else:
                hover_labels.append(
                    f"<b>{route_label}</b> | Stop #{seq_pos}<br>"
                    f"Customer {nid}<br>Demand: {instance.demands[nid]}<br>"
                    f"Coords: ({instance.coords[nid][0]}, {instance.coords[nid][1]})"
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
        marker_sizes = (
            [
                10 if nid == instance.depot_id else 5 + 9 * (instance.demands[nid] / max_dem)
                for nid in route
            ]
            if scale_by_demand
            else 6
        )
        fig.add_trace(
            go.Scatter(
                x=rx,
                y=ry,
                mode="lines+markers",
                name=f"{route_label} (d={dist_r}, ld={load_r})",
                line=dict(width=2.1, color=color),
                marker=dict(size=marker_sizes, color=color, line=dict(width=0.6, color="#FFFFFF")),
                text=hover_labels,
                hoverinfo="text",
            )
        )
        if show_arrows and len(route) >= 3:
            for u, v in zip(route[:-1], route[1:]):
                x0, y0 = instance.coords[u]
                x1, y1 = instance.coords[v]
                annotations.append(
                    dict(
                        ax=x0,
                        ay=y0,
                        x=x1,
                        y=y1,
                        xref="x",
                        yref="y",
                        axref="x",
                        ayref="y",
                        showarrow=True,
                        arrowhead=2,
                        arrowsize=1.0,
                        arrowwidth=1.4,
                        arrowcolor=color,
                        opacity=0.75,
                    )
                )

    dx, dy = instance.coords[instance.depot_id]
    fig.add_trace(
        go.Scatter(
            x=[dx],
            y=[dy],
            mode="markers",
            name=f"Depot ({instance.depot_id})",
            marker=dict(
                size=22,
                color="rgba(220, 38, 38, 0.20)",
                symbol="circle",
            ),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[dx],
            y=[dy],
            mode="markers",
            name=f"Depot ({instance.depot_id})",
            marker=dict(
                size=15,
                color="#DC2626",
                symbol="star",
                line=dict(width=1.5, color="#FFFFFF"),
            ),
            text=[f"<b>Depot {instance.depot_id}</b><br>Coords: ({dx}, {dy})"],
            hoverinfo="text",
        )
    )

    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#0F172A")),
        xaxis=dict(title="X Coordinate", gridcolor="#E2E8F0", zerolinecolor="#CBD5E1"),
        yaxis=dict(title="Y Coordinate", gridcolor="#E2E8F0", zerolinecolor="#CBD5E1"),
        plot_bgcolor="#F8FAFC",
        paper_bgcolor="#FFFFFF",
        height=580,
        annotations=annotations,
        legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.02, font=dict(size=11)),
        margin=dict(l=40, r=40, t=55, b=40),
        hovermode="closest",
    )
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def _plot_utilization_chart(df_routes: pd.DataFrame) -> go.Figure:
    """Bar chart of vehicle capacity utilization sorted descending with 100% line."""
    df_sorted = df_routes.sort_values("Utilization (%)", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=df_sorted["Utilization (%)"],
            y=df_sorted["Vehicle"],
            orientation="h",
            marker=dict(
                color=df_sorted["Utilization (%)"],
                colorscale=[[0.0, "#93C5FD"], [0.6, "#0F4C81"], [1.0, "#059669"]],
                cmin=0,
                cmax=100,
            ),
            text=[f"{v:.1f}%" for v in df_sorted["Utilization (%)"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Utilization: %{x:.1f}%<extra></extra>",
        )
    )
    fig.add_vline(
        x=100,
        line_dash="dash",
        line_color="#DC2626",
        annotation_text="100% Capacity",
        annotation_position="top right",
    )
    fig.update_layout(
        title=dict(text="Vehicle Capacity Utilization (%)", font=dict(size=14, color="#0F172A")),
        xaxis=dict(title="Utilization (%)", range=[0, 115], gridcolor="#E2E8F0"),
        yaxis=dict(title="", tickfont=dict(size=10)),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        height=max(320, min(560, 18 * len(df_sorted) + 100)),
        margin=dict(l=20, r=30, t=45, b=35),
    )
    return fig


def _plot_distance_vs_stops(df_routes: pd.DataFrame) -> go.Figure:
    """Scatter chart of Route Distance vs. Customers Served, sized by Load."""
    fig = px.scatter(
        df_routes,
        x="Customers",
        y="Distance (EUC_2D)",
        size="Load",
        color="Utilization (%)",
        color_continuous_scale="Teal",
        hover_name="Vehicle",
        hover_data={"Load": True, "Capacity": True, "Utilization (%)": True},
        title="Route Distance vs. Customer Stops",
    )
    fig.update_layout(
        title_font=dict(size=14, color="#0F172A"),
        xaxis=dict(title="Customers Served", gridcolor="#E2E8F0"),
        yaxis=dict(title="Route Distance (EUC_2D)", gridcolor="#E2E8F0"),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        height=380,
        margin=dict(l=20, r=20, t=45, b=35),
    )
    return fig


def _render_result_view(
    instance: CVRPInstance,
    result: SolveResult,
    key_prefix: str,
) -> None:
    """Render status badges, KPIs, route map, managerial charts, breakdown table, and inspector."""
    feas_badge = (
        '<span class="pill pill-feasible">FEASIBLE</span>'
        if result.is_feasible
        else '<span class="pill pill-infeasible">INFEASIBLE</span>'
    )
    mode_badge_cls = "pill-benchmark" if "Benchmark" in result.mode_label else "pill-scenario"
    mode_badge = f'<span class="pill {mode_badge_cls}">{result.mode_label.upper()}</span>'
    meta_badges = (
        f'<span class="pill pill-meta">Seed: {result.seed}</span>'
        f'<span class="pill pill-meta">Limit: {result.time_limit_seconds:.0f}s</span>'
        f'<span class="pill pill-meta">Iterations: {result.iterations_completed:,}</span>'
    )
    st.markdown(
        f'<div class="badge-row">{feas_badge}{mode_badge}{meta_badges}</div>',
        unsafe_allow_html=True,
    )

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
    avg_util = (
        sum(ld / result.effective_capacity * 100.0 for ld in result.validation.route_loads)
        / len(result.validation.route_loads)
        if result.validation.route_loads and result.effective_capacity > 0
        else 0.0
    )
    col5.metric("Avg Fleet Utilization", f"{avg_util:.1f}%")

    if not result.is_feasible:
        st.error(result.status_message)
        if result.validation.errors:
            with st.expander("Validation Details", expanded=True):
                for err in result.validation.errors:
                    st.write(f"- {err}")

    if not result.routes:
        return

    df_routes = _build_route_dataframe(instance, result)
    route_names = df_routes["Vehicle"].tolist()

    ctrl1, ctrl2, ctrl3 = st.columns([3, 1.2, 1.2])
    with ctrl1:
        selected = st.multiselect(
            "Filter routes on map (leave empty to show all routes)",
            options=route_names,
            default=[],
            key=f"{key_prefix}_route_filter",
        )
    with ctrl2:
        scale_dem = st.checkbox(
            "Size nodes by demand",
            value=False,
            key=f"{key_prefix}_scale_dem",
        )
    with ctrl3:
        show_arrows = st.checkbox(
            "Show direction arrows",
            value=bool(selected),
            key=f"{key_prefix}_show_arrows",
            help="Best used when filtering 1–5 routes.",
        )

    fig_map = _plot_routes(
        instance,
        result,
        selected_routes=selected if selected else None,
        scale_by_demand=scale_dem,
        show_arrows=show_arrows,
        title=f"{result.mode_label} — {instance.name}",
    )
    st.plotly_chart(fig_map, use_container_width=True)

    chart_l, chart_r = st.columns(2)
    with chart_l:
        st.plotly_chart(_plot_utilization_chart(df_routes), use_container_width=True)
    with chart_r:
        st.plotly_chart(_plot_distance_vs_stops(df_routes), use_container_width=True)

    if result.convergence_history:
        st.plotly_chart(
            _plot_convergence_history(
                result.convergence_history,
                title="How the Best Solution Was Found (Convergence History)",
                height=340,
            ),
            use_container_width=True,
        )

    st.subheader("Single-Route Inspector")
    chosen_route = st.selectbox(
        "Select a vehicle route to inspect stop-by-stop",
        options=route_names,
        key=f"{key_prefix}_inspector_select",
    )
    r_idx = route_names.index(chosen_route)
    r_row = df_routes.iloc[r_idx]
    ic1, ic2, ic3, ic4 = st.columns(4)
    ic1.metric("Stops (Customers)", int(r_row["Customers"]))
    ic2.metric("Route Distance", f"{int(r_row['Distance (EUC_2D)']):,}")
    ic3.metric("Route Load / Cap", f"{r_row['Load']} / {r_row['Capacity']}")
    ic4.metric("Utilization", f"{r_row['Utilization (%)']:.1f}%")
    st.markdown(
        f'<div class="inspector-card"><strong>Visit Sequence:</strong><br>'
        f'<code>{r_row["Visit Sequence"]}</code></div>',
        unsafe_allow_html=True,
    )

    st.subheader("Vehicle-Wise Route Breakdown")
    st.dataframe(
        df_routes,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Distance (EUC_2D)": st.column_config.NumberColumn(format="%d"),
            "Utilization (%)": st.column_config.ProgressColumn(
                "Utilization (%)",
                min_value=0.0,
                max_value=100.0,
                format="%.1f%%",
            ),
        },
    )

    csv_bytes = df_routes.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Route Breakdown (CSV)",
        data=csv_bytes,
        file_name=f"{instance.name}_{key_prefix}_routes.csv",
        mime="text/csv",
        key=f"{key_prefix}_download_csv",
    )


def main() -> None:
    _inject_custom_css()

    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-title">🚚 Vehicle Routing Decision-Support System</div>
            <p class="hero-sub">
                Executive Capacitated Vehicle Routing (CVRP) optimizer, route visualizer,
                and operational scenario comparator — solving up to 400+ customers in ≤ 30 seconds.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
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
            st.markdown(
                f"""
                <div class="sidebar-grid">
                    <div class="sidebar-kv"><div class="sidebar-k">Instance</div><div class="sidebar-v">{instance.name}</div></div>
                    <div class="sidebar-kv"><div class="sidebar-k">Customers</div><div class="sidebar-v">{len(instance.customer_ids)}</div></div>
                    <div class="sidebar-kv"><div class="sidebar-k">Capacity</div><div class="sidebar-v">{instance.capacity}</div></div>
                    <div class="sidebar-kv"><div class="sidebar-k">Total Demand</div><div class="sidebar-v">{total_demand:,}</div></div>
                    <div class="sidebar-kv"><div class="sidebar-k">Depot ID</div><div class="sidebar-v">{instance.depot_id}</div></div>
                    <div class="sidebar-kv"><div class="sidebar-k">Min Vehicles</div><div class="sidebar-v">{min_vehicles}</div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.divider()
            st.subheader("2. Default Benchmark Mode")
            st.caption(
                f"Original capacity (`{instance.capacity}`), unrestricted fleet, "
                f"integer `EUC_2D` distance, `{DEFAULT_TIME_LIMIT_SECONDS:.0f}s` limit, "
                f"seed `{DEFAULT_SEED}`."
            )
            if st.button("Run Default Benchmark Mode", type="primary", use_container_width=True):
                st.session_state["run_benchmark_now"] = True

    if parse_error:
        st.error(f"Could not parse uploaded `.vrp` file: {parse_error}")
        return

    if instance is None:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                """
                <div class="step-card">
                    <div class="step-num">Step 1</div>
                    <div class="step-title">Upload .vrp Instance</div>
                    <p class="step-desc">
                        Select any standard TSPLIB/CVRPLIB single-depot <code>EUC_2D</code>
                        <code>.vrp</code> file in the sidebar. Processed strictly in memory.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                """
                <div class="step-card">
                    <div class="step-num">Step 2</div>
                    <div class="step-title">Run Benchmark (≤ 30s)</div>
                    <p class="step-desc">
                        Compute feasible routes using our custom Clarke-Wright + Ruin-and-Recreate
                        + Granular Local Search solver with independent validation.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                """
                <div class="step-card">
                    <div class="step-num">Step 3</div>
                    <div class="step-title">Explore &amp; Compare</div>
                    <p class="step-desc">
                        Inspect interactive Plotly route maps, vehicle utilization charts,
                        stop sequences, and what-if operational scenarios.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)
        with st.expander("Supported .vrp Format Specification", expanded=True):
            st.markdown(
                """
                - `TYPE : CVRP`
                - `EDGE_WEIGHT_TYPE : EUC_2D`
                - `DIMENSION` and `CAPACITY` headers
                - `NODE_COORD_SECTION`, `DEMAND_SECTION`, and `DEPOT_SECTION` (single depot with demand `0`)
                """
            )
        return

    tab_bench, tab_scenario, tab_method = st.tabs(
        [
            "📊 Default Benchmark Results",
            "⚖️ Operational Scenario & What-If Analysis",
            "📘 Methodology & Validation Rules",
        ]
    )

    with tab_bench:
        if st.session_state.pop("run_benchmark_now", False):
            st.session_state["benchmark_result"] = _run_with_live_stream(
                instance,
                time_limit_seconds=DEFAULT_TIME_LIMIT_SECONDS,
                seed=DEFAULT_SEED,
                mode_label="Default Benchmark Mode",
            )
        bench_res: SolveResult | None = st.session_state.get("benchmark_result")
        if bench_res is None:
            st.info(
                "Network nodes have been prepared from your uploaded `.vrp` file. "
                "Click **Run Default Benchmark Mode** in the sidebar to watch the solver "
                "connect routes and detect the best feasible solution live."
            )
            st.plotly_chart(_plot_prepared_nodes(instance), use_container_width=True)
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
            sc_inst = build_scaled_instance(instance, demand_scale=demand_scale)
            st.session_state["scenario_instance"] = sc_inst
            st.session_state["scenario_result"] = _run_with_live_stream(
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

        st.subheader("Fleet Configuration Cost Estimator")
        st.caption(
            "Managerial cost comparison (kept separate from the Default Benchmark distance objective)."
        )
        cost_c1, cost_c2 = st.columns(2)
        with cost_c1:
            fixed_per_vehicle = st.number_input(
                "Fixed Cost per Vehicle ($ / day)",
                min_value=0.0,
                value=250.0,
                step=25.0,
                key="scenario_fixed_cost",
            )
        with cost_c2:
            var_per_dist = st.number_input(
                "Variable Cost per Distance Unit ($ / unit)",
                min_value=0.0,
                value=1.0,
                step=0.1,
                key="scenario_var_cost",
            )

        if sc_res is not None and sc_inst_stored is not None:
            sc_fixed_total = sc_res.vehicles_used * fixed_per_vehicle
            sc_var_total = (sc_res.total_distance or 0) * var_per_dist
            sc_total_cost = sc_fixed_total + sc_var_total

            if bench_res_stored is not None:
                b_fixed_total = bench_res_stored.vehicles_used * fixed_per_vehicle
                b_var_total = (bench_res_stored.total_distance or 0) * var_per_dist
                b_total_cost = b_fixed_total + b_var_total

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
                b_avg_u = round(sum(b_utils) / len(b_utils), 1)
                s_avg_u = round(sum(s_utils) / len(s_utils), 1)

                d1, d2, d3, d4 = st.columns(4)
                if bench_res_stored.total_distance is not None and sc_res.total_distance is not None:
                    d1.metric(
                        "Scenario Total Distance",
                        f"{sc_res.total_distance:,}",
                        delta=f"{sc_res.total_distance - bench_res_stored.total_distance:+,}",
                        delta_color="inverse",
                    )
                else:
                    d1.metric("Scenario Total Distance", "N/A")
                d2.metric(
                    "Scenario Vehicles",
                    sc_res.vehicles_used,
                    delta=f"{sc_res.vehicles_used - bench_res_stored.vehicles_used:+d}",
                    delta_color="inverse",
                )
                d3.metric(
                    "Scenario Avg Utilization",
                    f"{s_avg_u:.1f}%",
                    delta=f"{s_avg_u - b_avg_u:+.1f}%",
                )
                if sc_res.is_feasible and bench_res_stored.is_feasible:
                    d4.metric(
                        "Scenario Operating Cost",
                        f"${sc_total_cost:,.2f}",
                        delta=f"${sc_total_cost - b_total_cost:+,.2f}",
                        delta_color="inverse",
                    )
                else:
                    d4.metric("Scenario Operating Cost", "N/A")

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
                            "Default Benchmark": b_avg_u,
                            "Scenario": s_avg_u,
                        },
                        {
                            "Metric": "Fixed Fleet Cost ($)",
                            "Default Benchmark": round(b_fixed_total, 2),
                            "Scenario": round(sc_fixed_total, 2),
                        },
                        {
                            "Metric": "Variable Distance Cost ($)",
                            "Default Benchmark": round(b_var_total, 2),
                            "Scenario": round(sc_var_total, 2),
                        },
                        {
                            "Metric": "Total Operating Cost ($)",
                            "Default Benchmark": round(b_total_cost, 2),
                            "Scenario": round(sc_total_cost, 2),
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
                tbl_col, chart_col = st.columns([1.1, 1.2])
                with tbl_col:
                    st.dataframe(comp_df, use_container_width=True, hide_index=True)
                with chart_col:
                    if bench_res_stored.total_distance is not None and sc_res.total_distance is not None:
                        fig_comp = go.Figure(
                            data=[
                                go.Bar(
                                    name="Default Benchmark",
                                    x=["Total Distance", "Vehicles × 1,000", "Avg Util (%) × 100"],
                                    y=[
                                        bench_res_stored.total_distance,
                                        bench_res_stored.vehicles_used * 1000,
                                        b_avg_u * 100,
                                    ],
                                    marker_color="#0F4C81",
                                ),
                                go.Bar(
                                    name="Scenario",
                                    x=["Total Distance", "Vehicles × 1,000", "Avg Util (%) × 100"],
                                    y=[
                                        sc_res.total_distance,
                                        sc_res.vehicles_used * 1000,
                                        s_avg_u * 100,
                                    ],
                                    marker_color="#059669",
                                ),
                            ]
                        )
                        fig_comp.update_layout(
                            barmode="group",
                            title="Baseline vs. Scenario Comparison (Scaled)",
                            plot_bgcolor="#FFFFFF",
                            paper_bgcolor="#FFFFFF",
                            height=300,
                            margin=dict(l=20, r=20, t=40, b=20),
                        )
                        st.plotly_chart(fig_comp, use_container_width=True)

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
