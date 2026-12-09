# AURA — Universal Autonomous Mission Management & Decision Engine


AURA is an offline-first, neuro-symbolic mission management and decision engine for autonomous vehicles, initially targeting a single simulated multirotor UAV profile (`uav_drone`).

## Architecture & Modules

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
tests/
  unit/                           # Unit tests for core, planning, safety, sim, DB, AI, API config
  integration/                    # Service, LangGraph orchestrator, and FastAPI backend tests
```

## Setup & Local Ollama Requirements

### 1. Python Environment (Python 3.13.5)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### 2. Ollama Installation & Model Downloads (Offline Runtime)

1. Install Ollama from https://ollama.com/download (or verify `ollama --version`).
2. Start the local Ollama daemon:
   ```powershell
   ollama serve
   ```
3. Pull the primary and fallback local models once while online:
   ```powershell
   ollama pull qwen2.5:7b
   ollama pull qwen2.5:3b
   ```

## FastAPI Backend & Configuration

### Environment Variables (`AURA_*`)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `AURA_API_ENV` | `development` | Environment mode (`development`, `staging`, `production`, `test`) |
| `AURA_API_HOST` | `127.0.0.1` | Bind host for Uvicorn |
| `AURA_API_PORT` | `8000` | Bind port for Uvicorn |
| `AURA_LOG_LEVEL` | `INFO` | Logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`) |
| `AURA_DB_PATH` | `data/aura_audit.db` | SQLite audit database path |
| `AURA_VEHICLE_PROFILE_PATH` | `configs/vehicles/uav_drone.yaml` | Active YAML vehicle profile |
| `AURA_SCENARIOS_DIR` | `scenarios` | Directory of JSON scenario world definitions |
| `AURA_SIM_TICK_INTERVAL_S` | `0.25` | Async background loop sleep interval (seconds) |
| `AURA_SIM_STEP_DT_S` | `1.0` | Simulated physics step per tick (seconds) |
| `AURA_OLLAMA_HOST` | `http://localhost:11434` | Local Ollama daemon URL |
| `AURA_OLLAMA_PRIMARY_MODEL` | `qwen2.5:7b` | Primary local model |
| `AURA_OLLAMA_FALLBACK_MODEL` | `qwen2.5:3b` | Fallback local model (empty string disables) |
| `AURA_CORS_ALLOW_ORIGINS` | `["http://localhost:8501","http://127.0.0.1:8501"]` | Allowed CORS origins |

### Starting the FastAPI Backend

```powershell
.\.venv\Scripts\uvicorn.exe aura.api.app:app --host 127.0.0.1 --port 8000
```

Interactive OpenAPI documentation is available at `http://127.0.0.1:8000/docs`.

### REST API Endpoints (`/api/v1`)

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/v1/health` | Backend, SQLite, simulator, and live Ollama health status |
| `GET` | `/api/v1/scenarios` | Available scenarios with ENU sectors and no-go polygons |
| `POST` | `/api/v1/missions` | Interpret NL instruction, plan route/energy, and evaluate safety |
| `GET` | `/api/v1/missions` | List persisted mission history |
| `GET` | `/api/v1/missions/{mission_id}` | Retrieve mission plan, review packet, and execution state |
| `GET` | `/api/v1/missions/{mission_id}/audit` | Retrieve chronological append-only audit events |
| `POST` | `/api/v1/missions/{mission_id}/approve` | Approve exact `plan_hash` and start background simulation |
| `POST` | `/api/v1/missions/{mission_id}/reject` | Reject mission and record operator rejection in SQLite |
| `GET` | `/api/v1/missions/{mission_id}/telemetry` | Latest simulated vehicle telemetry |
| `GET` | `/api/v1/missions/{mission_id}/telemetry/history` | Historical simulated telemetry snapshots |
| `POST` | `/api/v1/missions/{mission_id}/pause` | Pause running simulation |
| `POST` | `/api/v1/missions/{mission_id}/resume` | Resume paused simulation |
| `POST` | `/api/v1/missions/{mission_id}/stop` | Gracefully stop active/paused mission |
| `POST` | `/api/v1/missions/{mission_id}/emergency-stop` | Immediately halt vehicle and cancel background task |

### Example API Workflow (`curl`)

```bash
# 1. Check backend & Ollama readiness
curl http://127.0.0.1:8000/api/v1/health

# 2. Submit natural-language mission (returns mission_id and review_packet.plan_hash)
curl -X POST http://127.0.0.1:8000/api/v1/missions \
  -H "Content-Type: application/json" \
  -d '{"instruction":"Inspect Sector Alpha at 50 meters altitude, hover for 60 seconds and return home.","scenario_id":"harbor_alpha","operator_id":"operator_1"}'

# 3. Approve mission using the exact SHA-256 plan_hash -> starts async simulation
curl -X POST http://127.0.0.1:8000/api/v1/missions/MSN-XXXXXXXXXXXX/approve \
  -H "Content-Type: application/json" \
  -d '{"operator_id":"operator_1","plan_hash":"<64_CHAR_SHA256_HASH>","approved":true}'

# 4. Monitor simulated telemetry & audit trail (or trigger emergency stop)
curl http://127.0.0.1:8000/api/v1/missions/MSN-XXXXXXXXXXXX/telemetry
curl http://127.0.0.1:8000/api/v1/missions/MSN-XXXXXXXXXXXX/audit
curl -X POST http://127.0.0.1:8000/api/v1/missions/MSN-XXXXXXXXXXXX/emergency-stop \
  -H "Content-Type: application/json" \
  -d '{"operator_id":"operator_1","reason":"Manual abort"}'
```

## Running Tests

```powershell
# Run the complete regression & API integration suite (offline, mocked Ollama)
.\.venv\Scripts\python.exe -m pytest
```
