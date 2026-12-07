# AURA — Universal Autonomous Mission Management & Decision Engine

**Current Stage:** Step 2 — SQLite Audit Repository & Python Kinematic UAV Simulator Adapter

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
    mission_builder.py            # Deterministic end-to-end mission assembly pipeline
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
tests/
  unit/                           # Unit tests for core, planning, safety, simulator, and audit DB
  integration/                    # End-to-end service lifecycle, fault, and safety-gating tests
```

### Key Engineering Decisions
- **Step 1 (Deterministic Core):** 2.5D altitude-band A\* with continuous Shapely collision-checked smoothing, segmented 7-phase UAV energy estimation, and a fail-closed 9-rule Python safety gate.
- **Step 2 (Simulation & Auditing):**
  - `BaseSimulatorAdapter` decouples execution from AURA's planning/safety core.
  - `PythonKinematicUAVAdapter` deterministically simulates 3D waypoint motion, heading, ground speed, WGS84/ENU tracking, segmented battery consumption, pause/resume/stop/emergency-stop, and fault injection (`LOW_BATTERY`, `COMMUNICATION_LOSS`, `MOTOR_FAILURE`, `GPS_FAILURE`).
  - `SQLiteAuditRepository` uses parameterized transactions, UTC timestamps, UUID event IDs, schema versioning (`schema_migrations`), and SQLite triggers preventing `UPDATE`/`DELETE` on `audit_events` and `telemetry_snapshots`.
  - `MissionExecutionService` blocks execution unless both the Safety Gate (`APPROVED`) and explicit operator approval bound to the mission's SHA-256 `plan_hash` are recorded.

## Setup & Verification

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
```

### End-to-End Plan -> Approve -> Simulate -> Audit Example

```powershell
.\.venv\Scripts\python.exe -c "
from aura.core import MissionIntent, load_scenario, load_vehicle_profile
from aura.planning import build_planned_mission
from aura.services import MissionExecutionService
from aura.simulation import PythonKinematicUAVAdapter
from aura.storage import SQLiteAuditRepository

profile = load_vehicle_profile('configs/vehicles/uav_drone.yaml')
scenario = load_scenario('scenarios/harbor_alpha.json')
intent = MissionIntent(
    mission_id='MSN-DEMO-002',
    vehicle_id='uav_drone',
    scenario_id='harbor_alpha',
    target_sector='sector_alpha',
    requested_altitude_m=50.0,
)
outcome = build_planned_mission(intent, profile, scenario)
planned = outcome.planned_mission

repo = SQLiteAuditRepository(':memory:')
sim = PythonKinematicUAVAdapter(profile, scenario)
service = MissionExecutionService(repo, sim)
service.initialize_simulator()
service.register_planned_mission(planned)
service.approve_mission(planned.mission_id, planned.plan_hash, operator_id='operator_1')
service.start_mission(planned.mission_id)
final_state = service.run_mission_to_completion(planned.mission_id, dt_s=1.0)
tel = service.get_live_telemetry()
events = service.get_mission_events(planned.mission_id)

print('Phase:', final_state.phase.value, '| Elapsed (s):', tel.sim_elapsed_s)
print('Planned remaining (%):', planned.energy_report.estimated_remaining_pct, '| Sim battery (%):', tel.battery_pct)
print('Audit events:', [e.event_type.value for e in events])
print('Telemetry snapshots logged:', len(service.get_telemetry_history(planned.mission_id)))
repo.close()
"
```
