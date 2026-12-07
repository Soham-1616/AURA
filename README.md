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
tests/
  unit/                           # Unit tests for core, planning, safety, sim, DB, Ollama, parser
  integration/                    # End-to-end service and LangGraph orchestrator tests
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

### 3. Local Model Configuration

Configured via `OllamaClientConfig`:
- `host`: `"http://localhost:11434"`
- `primary_model`: `"qwen2.5:7b"`
- `fallback_model`: `"qwen2.5:3b"` (used automatically if `qwen2.5:7b` is unavailable or times out; output still passes strict Pydantic validation)
- `temperature`: `0.0` (deterministic structured extraction)
- `timeout_s`: `60.0`

## Running Step 3 Components

### Run the Complete Offline Test Suite (90 tests, no running Ollama daemon required)

```powershell
.\.venv\Scripts\python.exe -m pytest
```

### Run the Natural-Language Mission Parser (requires running `ollama serve`)

```powershell
.\.venv\Scripts\python.exe -c "
from aura.ai import NaturalLanguageMissionParser, OllamaClientConfig, OllamaStructuredClient
from aura.core import load_scenario, load_vehicle_profile

profile = load_vehicle_profile('configs/vehicles/uav_drone.yaml')
scenario = load_scenario('scenarios/harbor_alpha.json')
parser = NaturalLanguageMissionParser(OllamaStructuredClient(OllamaClientConfig()))
res = parser.parse(
    mission_id='MSN-NL-001',
    instruction='Inspect Sector Alpha at 50 meters altitude, hover for 60 seconds and return home.',
    profile=profile,
    scenario=scenario,
)
print('Status:', res.status.value, '| Model:', res.model_used)
print(res.intent.model_dump_json(indent=2) if res.intent else res.error_message)
"
```

Example structured `MissionIntent` output:

```json
{
  "mission_id": "MSN-NL-001",
  "vehicle_id": "uav_drone",
  "scenario_id": "harbor_alpha",
  "goal_type": "inspect_area",
  "target_sector": "sector_alpha",
  "target_lat_deg": null,
  "target_lon_deg": null,
  "requested_altitude_m": 50.0,
  "inspect_duration_s": 60.0,
  "avoid_zone_ids": [],
  "return_to_base": true,
  "initial_battery_pct": 100.0
}
```

### Execute the LangGraph Workflow with Human Approval (requires running `ollama serve`)

```powershell
.\.venv\Scripts\python.exe -c "
from aura.ai import NaturalLanguageMissionParser, OllamaStructuredClient
from aura.core import load_scenario, load_vehicle_profile
from aura.orchestrator import MissionOrchestrator
from aura.services import MissionExecutionService
from aura.simulation import PythonKinematicUAVAdapter
from aura.storage import SQLiteAuditRepository

profile = load_vehicle_profile('configs/vehicles/uav_drone.yaml')
scenario = load_scenario('scenarios/harbor_alpha.json')
repo = SQLiteAuditRepository('data/aura_audit.db')
sim = PythonKinematicUAVAdapter(profile, scenario)
service = MissionExecutionService(repo, sim)
service.initialize_simulator()

orchestrator = MissionOrchestrator(
    parser=NaturalLanguageMissionParser(OllamaStructuredClient()),
    execution_service=service,
    profile=profile,
    scenario=scenario,
)

# 1. Start workflow -> pauses via LangGraph interrupt() at HUMAN_APPROVAL
paused = orchestrator.start_mission_workflow(
    mission_id='MSN-LG-LIVE-001',
    instruction='Inspect Sector Alpha at 50 meters altitude, hover for 60 seconds and return home.',
)
print('Paused status:', paused.status, '| Plan hash:', paused.approval_packet.plan_hash)

# 2. Resume with explicit operator approval bound to the exact plan hash
final = orchestrator.submit_approval_decision(
    mission_id='MSN-LG-LIVE-001',
    approved=True,
    operator_id='operator_1',
    plan_hash=paused.approval_packet.plan_hash,
)
print('Final status:', final.status, '| Battery (%):', final.telemetry_snapshot.battery_pct)
repo.close()
"
```

### How Human Approval Works
1. `MissionOrchestrator` runs `INTERPRET -> VALIDATE_SCHEMA -> PLAN_ROUTE -> ESTIMATE_ENERGY -> SAFETY_GATE`.
2. Any mission rejected by the deterministic safety gate stops immediately (`SAFETY_REJECTED`) and never reaches approval or dispatch.
3. Safety-approved missions pause inside `HUMAN_APPROVAL` using LangGraph `interrupt()` and `MemorySaver` checkpointing, emitting an `ApprovalReviewPacket` (original prompt, `MissionIntent`, route waypoints, energy report, safety rules, and SHA-256 `plan_hash`).
4. Resuming with `submit_approval_decision(...)` verifies `approved=True` and `decision.plan_hash == planned_mission.plan_hash`, records the decision in SQLite, and only then dispatches execution to `MissionExecutionService`.
