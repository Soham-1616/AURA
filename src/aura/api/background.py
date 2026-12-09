"""Asynchronous background simulation runner for non-blocking mission execution."""

from __future__ import annotations

import asyncio
import logging
from contextlib import suppress

from aura.api.exceptions import StateConflictError
from aura.core.schemas import ExecutionPhase, ExecutionState
from aura.services.mission_service import MissionExecutionService
from aura.simulation.models import SimulatorError

logger = logging.getLogger("aura.api.background")

_TERMINAL_PHASES = frozenset(
    {
        ExecutionPhase.COMPLETED,
        ExecutionPhase.FAILED,
        ExecutionPhase.ABORTED,
        ExecutionPhase.LINK_LOST,
    }
)


class SimulationBackgroundRunner:
    """Manages a single asyncio background simulation loop with safe locking and cancellation."""

    def __init__(
        self,
        execution_service: MissionExecutionService,
        tick_interval_s: float = 0.25,
        step_dt_s: float = 1.0,
    ) -> None:
        if tick_interval_s <= 0.0:
            raise ValueError("tick_interval_s must be positive")
        if step_dt_s <= 0.0:
            raise ValueError("step_dt_s must be positive")

        self._service = execution_service
        self._tick_interval_s = tick_interval_s
        self._step_dt_s = step_dt_s

        # _task_lock guards active task creation/cancellation; _sim_lock serializes simulator mutations.
        self._task_lock = asyncio.Lock()
        self._sim_lock = asyncio.Lock()
        self._active_task: asyncio.Task[None] | None = None
        self._active_mission_id: str | None = None

    @property
    def sim_lock(self) -> asyncio.Lock:
        """Lock protecting synchronous simulator state mutations across handlers and ticks."""
        return self._sim_lock

    @property
    def active_mission_id(self) -> str | None:
        """Return mission_id currently owned by an active background task, if any."""
        if self._active_task is not None and not self._active_task.done():
            return self._active_mission_id
        return None

    def is_running(self) -> bool:
        """Return True if a background simulation task is currently active."""
        return self._active_task is not None and not self._active_task.done()

    async def start(self, mission_id: str) -> None:
        """Launch background simulation ticks for an already-dispatched mission."""
        async with self._task_lock:
            if self._active_task is not None and not self._active_task.done():
                raise StateConflictError(
                    f"Duplicate simulation rejected: mission '{self._active_mission_id}' is already active."
                )
            self._active_mission_id = mission_id
            self._active_task = asyncio.create_task(
                self._run_loop(mission_id),
                name=f"aura-sim-{mission_id}",
            )
            logger.info("Started background simulation task for mission %s", mission_id)

    async def stop_task(self) -> None:
        """Cancel and await any active background simulation task without modifying simulator state."""
        async with self._task_lock:
            task = self._active_task
            mission_id = self._active_mission_id
            if task is not None and not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
                logger.info("Stopped background simulation task for mission %s", mission_id)
            self._active_task = None
            self._active_mission_id = None

    async def emergency_stop(
        self, mission_id: str, reason: str, operator_id: str
    ) -> ExecutionState:
        """Execute immediate emergency stop on simulator, then cancel background task."""
        async with self._sim_lock:
            state = self._service.emergency_stop(
                mission_id=mission_id,
                reason=reason or "Emergency stop triggered",
                operator_id=operator_id,
            )
        await self.stop_task()
        logger.warning(
            "Emergency stop completed for mission %s by operator %s: %s",
            mission_id,
            operator_id,
            reason,
        )
        return state

    async def stop_mission(
        self, mission_id: str, reason: str, operator_id: str
    ) -> ExecutionState:
        """Gracefully stop an active or paused mission and terminate its background task."""
        async with self._sim_lock:
            state = self._service.stop_mission(
                mission_id=mission_id,
                reason=reason or "Operator stop requested",
                operator_id=operator_id,
            )
        await self.stop_task()
        return state

    async def wait_for_completion(self, timeout_s: float | None = None) -> None:
        """Await the currently active background simulation task (used in tests and shutdown)."""
        task = self._active_task
        if task is None:
            return
        if timeout_s is not None:
            await asyncio.wait_for(asyncio.shield(task), timeout=timeout_s)
        else:
            await task

    async def shutdown(self) -> None:
        """Cancel and clean up any running background tasks during application shutdown."""
        await self.stop_task()

    async def _run_loop(self, mission_id: str) -> None:
        try:
            while True:
                await asyncio.sleep(self._tick_interval_s)
                async with self._sim_lock:
                    state = self._service.get_execution_state()
                    if state.mission_id != mission_id:
                        logger.info(
                            "Background loop exiting: active mission changed (%s != %s)",
                            state.mission_id,
                            mission_id,
                        )
                        break

                    if state.phase == ExecutionPhase.PAUSED:
                        continue

                    if state.phase != ExecutionPhase.RUNNING:
                        logger.info(
                            "Background loop exiting for mission %s in phase %s",
                            mission_id,
                            state.phase.value,
                        )
                        break

                    snapshot = self._service.step_simulation(mission_id, self._step_dt_s)
                    if snapshot.phase in _TERMINAL_PHASES:
                        logger.info(
                            "Mission %s reached terminal phase %s at sim_elapsed_s=%.2f",
                            mission_id,
                            snapshot.phase.value,
                            snapshot.sim_elapsed_s,
                        )
                        break
        except asyncio.CancelledError:
            logger.info("Background simulation task cancelled for mission %s", mission_id)
            raise
        except SimulatorError as exc:
            logger.error("Simulator error in background loop for %s: %s", mission_id, exc)
        except Exception:
            logger.exception("Unexpected error in background simulation loop for %s", mission_id)
        finally:
            current = asyncio.current_task()
            if self._active_task is current:
                self._active_task = None
                self._active_mission_id = None
