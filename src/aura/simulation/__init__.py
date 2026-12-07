"""Simulator abstraction and virtual vehicle adapters for AURA."""

from aura.simulation.base import BaseSimulatorAdapter
from aura.simulation.kinematic_uav import PythonKinematicUAVAdapter
from aura.simulation.models import (
    FaultInjectionRule,
    FaultType,
    MissionAuthorizationError,
    SimulatorError,
    SimulatorStateError,
    TelemetrySnapshot,
)

__all__ = [
    "BaseSimulatorAdapter",
    "FaultInjectionRule",
    "FaultType",
    "MissionAuthorizationError",
    "PythonKinematicUAVAdapter",
    "SimulatorError",
    "SimulatorStateError",
    "TelemetrySnapshot",
]
