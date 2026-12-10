# CVRP Vehicle Routing Decision-Support System

An interactive Python and Streamlit application for solving the classical single-depot Capacitated Vehicle Routing Problem (CVRP), visualizing vehicle routes, validating feasibility, and comparing operational what-if scenarios.

## Features

- **In-Memory `.vrp` Upload & Parsing:** Accepts any compatible standard TSPLIB/CVRPLIB single-depot `EUC_2D` CVRP `.vrp` file regardless of filename, processed strictly in server memory per session.
- **Custom Metaheuristic Solver:** Implemented from scratch using multi-parameter Clarke-Wright Parallel Savings, Iterated Ruin-and-Recreate, and Granular Local Search (intra-route 2-opt, relocate, swap) under a strict 30-second monotonic wall-clock deadline.
- **Independent Post-Run Validator:** Verifies customer coverage, depot start/end legs, capacity limits, and exact `EUC_2D` integer distance (`floor(sqrt(dx^2 + dy^2) + 0.5)`).
- **Interactive Dashboard & Scenario Analysis:** Plotly route map, vehicle-wise load/utilization breakdown, and side-by-side comparison of Default Benchmark Mode against capacity, demand-scaling, or fleet-size scenarios.
- **Reproducible Non-Browser CLI:** `solve_cli.py` invokes the exact same parser, solver, validator, and Default Benchmark Mode settings as `app.py`.

## Local Setup (Windows / macOS)

Tested with **Python 3.12** (`3.12.0`).

### 1. Create and populate `.venv`

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

### 2. Run the Streamlit Application

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

### 3. Run the Reproducible CLI Entry Point

```powershell
.venv\Scripts\python.exe solve_cli.py path/to/instance.vrp
```

### 4. Run Automated Tests

```powershell
.venv\Scripts\python.exe -m pytest -v
```

## Deployment on Streamlit Community Cloud

1. Push `app.py`, `cvrp_core.py`, `cvrp_solver.py`, `solve_cli.py`, `requirements.txt`, `README.md`, `.gitignore`, and `tests/` to a public GitHub repository (keep `.vrp` instances, `NOTE.md`, and `.venv/` excluded).
2. In Streamlit Community Cloud, create a new app pointing to `app.py` on branch `main` with Python **3.12**.
3. Open the deployed URL and upload any compatible `.vrp` file through the sidebar uploader.
