# AURA — Universal Autonomous Mission Management & Decision Engine


AURA is an offline-first, neuro-symbolic mission management and decision engine for autonomous vehicles, initially targeting a single simulated multirotor UAV profile (`uav_drone`).

## Architecture & Modules

```text
Streamlit Dashboard (HTTP only)  -->  FastAPI Backend (/api/v1)
                                         |-- LangGraph MissionOrchestrator
                                         |-- Ollama Local LLM + NL Mission Parser
                                         |-- 2.5D A* Planner & Segmented Energy Model
                                         |-- Deterministic Fail-Closed Safety Gate
                                         |-- MissionExecutionService & Async Runner
                                         |-- PythonKinematicUAVAdapter (Simulated)
                                         +-- SQLiteAuditRepository (Append-Only)
```

```text
configs/vehicles/uav_drone.yaml   # Simulated UAV limits, kinematics, energy rates, actions
scenarios/harbor_alpha.json       # Simulated coastal test world (origin, sectors, no-go zones)
src/aura/
  core/
    schemas.py                    # Canonical Pydantic v2 mission, safety, and execution schemas
    config.py                     # Typed YAML vehicle profile and JSON scenario loaders
    coordinates.py                # Exact ellipsoidal WGS84 <-> Local ENU converter (pyproj)
  planning/
    world.py                      # Shared 2.5D ENU obstacle geometry & clearance model (Shapely)
    astar.py                      # 2.5D altitude-band A* with collision-checked smoothing
    energy.py                     # Segmented UAV battery consumption & flight duration model
    mission_builder.py            # Deterministic end-to-end mission assembly & target resolution
  safety/
    gate.py                       # Pure-Python fail-closed deterministic safety validation engine
  simulation/
    models.py                     # TelemetrySnapshot, FaultInjectionRule, FaultType, error contracts
    base.py                       # Abstract BaseSimulatorAdapter interface
    kinematic_uav.py              # Deterministic PythonKinematicUAVAdapter (3D kinematics + faults)
  storage/
    database.py                   # SQLite connection manager, schema v1 migrations, append-only triggers
    audit_repo.py                 # Append-only SQLiteAuditRepository (missions, events, telemetry)
  services/
    mission_service.py            # FastAPI-ready MissionExecutionService bridging approval, sim, audit
  ai/
    ollama_client.py              # Modular local Ollama client (qwen2.5:7b + qwen2.5:3b fallback)
    mission_parser.py             # Natural-language -> MissionIntent parser with strict guardrails
  orchestrator/
    state.py                      # Typed LangGraph state, ApprovalReviewPacket, WorkflowResult
    workflow.py                   # THINK -> PLAN -> ACT -> VERIFY LangGraph + interrupt() approval
  api/
    config.py                     # Pydantic Settings (AURA_*) environment configuration
    schemas.py                    # Strict FastAPI request/response DTOs reusing domain schemas
    exceptions.py                 # Centralized HTTP exception mapping (no stack trace leakage)
    background.py                 # Asyncio SimulationBackgroundRunner (single-task lock, cancellation)
    dependencies.py               # Shared AppContainer managing DB, simulator, orchestrators, runner
    app.py                        # FastAPI application factory, lifespan, CORS, structured logging
    routes/                       # /api/v1 routers: health, missions, approvals, telemetry
  ui/
    config.py                     # Streamlit UISettings (AURA_UI_*)
    api_client.py                 # HTTP-only AuraApiClient (timeouts, error & schema validation)
    app.py                        # Dark mission-control Streamlit entry point
    components/                   # Modular panels: sidebar, composer, review, route_map, telemetry, audit
tests/
  unit/                           # Unit tests for core, planning, safety, sim, DB, AI, API, UI
  integration/                    # Service, LangGraph, FastAPI backend, and opt-in live Ollama tests
```

## Installation & Local Ollama Setup (Windows PowerShell)

### 1. Python Virtual Environment (Python 3.13.5)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### 2. Local Ollama Setup (Offline Runtime)

1. Install Ollama from https://ollama.com/download.
2. Start the local Ollama daemon:
   ```powershell
   ollama serve
   ```
3. Pull models once while online:
   ```powershell
   ollama pull qwen2.5:3b
   # Optional larger default model (requires sufficient VRAM):
   ollama pull qwen2.5:7b
   ```

## Environment Configuration

### Backend Variables (`AURA_*`)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `AURA_API_ENV` | `development` | Environment mode (`development`, `staging`, `production`, `test`) |
| `AURA_API_HOST` | `127.0.0.1` | Bind host for Uvicorn |
| `AURA_API_PORT` | `8000` | Bind port for Uvicorn |
| `AURA_DB_PATH` | `data/aura_audit.db` | SQLite audit database path |
| `AURA_SIM_TICK_INTERVAL_S` | `0.25` | Async background loop sleep interval (seconds) |
| `AURA_SIM_STEP_DT_S` | `1.0` | Simulated physics step per tick (seconds) |
| `AURA_OLLAMA_HOST` | `http://localhost:11434` | Local Ollama daemon URL |
| `AURA_OLLAMA_PRIMARY_MODEL` | `qwen2.5:7b` | Primary local model (set to `qwen2.5:3b` on 4GB VRAM systems) |
| `AURA_OLLAMA_FALLBACK_MODEL` | `qwen2.5:3b` | Fallback local model |
| `AURA_CORS_ALLOW_ORIGINS` | `["http://localhost:8501","http://127.0.0.1:8501"]` | Allowed CORS origins |

### Dashboard Variables (`AURA_UI_*`)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `AURA_UI_BACKEND_URL` | `http://127.0.0.1:8000` | Base URL of the FastAPI backend |
| `AURA_UI_REQUEST_TIMEOUT_S` | `15.0` | Standard API HTTP timeout (seconds) |
| `AURA_UI_SUBMIT_TIMEOUT_S` | `75.0` | Mission interpretation HTTP timeout (seconds) |
| `AURA_UI_TELEMETRY_REFRESH_INTERVAL_S` | `1.5` | Live telemetry fragment auto-refresh interval (seconds) |
| `AURA_UI_DEFAULT_OPERATOR_ID` | `operator_1` | Default operator identifier shown in sidebar |

## Running AURA (FastAPI + Streamlit)

Open **Terminal 1** (FastAPI Backend):

```powershell
# Optional if qwen2.5:7b hits GPU/VRAM limits on your machine:
$env:AURA_OLLAMA_PRIMARY_MODEL = "qwen2.5:3b"
.\.venv\Scripts\uvicorn.exe aura.api.app:app --host 127.0.0.1 --port 8000
```

Open **Terminal 2** (Streamlit Operator Dashboard):

```powershell
.\.venv\Scripts\streamlit.exe run src/aura/ui/app.py --server.port 8501
```

Then open `http://127.0.0.1:8501` in your browser (FastAPI OpenAPI docs are at `http://127.0.0.1:8000/docs`).

## Submitting & Approving a Mission in the Dashboard

1. Confirm sidebar badges show **BACKEND: ONLINE**, **SIMULATOR: READY**, and **OLLAMA: AVAILABLE**.
2. Enter your **Operator ID** and select `harbor_alpha` in the sidebar.
3. In **1. Mission Composer**, enter or click an example such as:
   `"Inspect Sector Alpha at 50 meters altitude, hover for 60 seconds and return home."`
   and click **Submit Mission to AURA**.
4. Open **2. Review & Approval** to inspect the interpreted intent, Plotly ENU route & no-go map, segmented energy breakdown, per-rule deterministic safety report, and SHA-256 `plan_hash`.
5. Click **Approve & Dispatch Mission** (or **Reject Mission** with a reason). Approval submits the exact `plan_hash` to `POST /api/v1/missions/{mission_id}/approve` and starts background simulation.
6. Monitor live **SIMULATED** telemetry, altitude/battery charts, and **Pause / Resume / Stop / EMERGENCY STOP** controls in **3. Live Telemetry & Controls**, and review all recorded events in **4. History & Audit Log**.

## Known Limitations

- **Simulated Telemetry Only:** Flight telemetry and execution come from `PythonKinematicUAVAdapter` (ideal 3D kinematics); real-world UAV hardware, ArduPilot SITL, and Gazebo adapters are not integrated yet.
- **Single Active Mission:** One mission executes on the simulated UAV at a time.
- **In-Memory LangGraph Checkpoints:** Pending `HUMAN_APPROVAL` checkpoints are stored in `MemorySaver()` and clear if the FastAPI process restarts (while SQLite mission and audit records persist).
- **Local RAG Not Yet Implemented:** Operational PDF/manual retrieval is deferred to the RAG integration step.

## Running Tests

```powershell
# Run full offline regression suite (no running Ollama daemon required)
.\.venv\Scripts\python.exe -m pytest

# Run live Ollama integration tests (requires `ollama serve` with `qwen2.5:3b`)
$env:AURA_RUN_LIVE_OLLAMA = "1"
.\.venv\Scripts\python.exe -m pytest tests/integration/test_live_ollama_parser.py -v
```
