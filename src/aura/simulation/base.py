"""Abstract simulator adapter interface independent of specific simulation engines."""

from __future__ import annotations

from abc import ABC, abstractmethod

from aura.core.schemas import ExecutionState, PlannedMission
from aura.simulation.models import TelemetrySnapshot


class BaseSimulatorAdapter(ABC):
    """Contract that every AURA virtual simulator or autopilot bridge must implement."""

    @abstractmethod
    def initialize(self) -> ExecutionState:
        """Initialize the simulator connection/world and transition to READY."""

    @abstractmethod
    def start_mission(self, mission: PlannedMission, approval_hash: str) -> ExecutionState:
        """Validate authorization and start executing an approved canonical mission."""

    @abstractmethod
    def stop_mission(self, reason: str = "Operator stop requested") -> ExecutionState:
        """Gracefully abort an active or paused mission."""

    @abstractmethod
    def pause_mission(self) -> ExecutionState:
        """Pause an actively running mission while holding position."""

    @abstractmethod
    def resume_mission(self) -> ExecutionState:
        """Resume a previously paused mission."""

    @abstractmethod
    def emergency_stop(self, reason: str = "Emergency stop triggered") -> ExecutionState:
        """Immediately halt all vehicle motion regardless of mission state."""

    @abstractmethod
    def get_telemetry(self) -> TelemetrySnapshot:
        """Return the latest normalized telemetry snapshot."""

    @abstractmethod
    def get_execution_state(self) -> ExecutionState:
        """Return the current ExecutionState contract for the active mission."""
