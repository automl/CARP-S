"""CARPS TrialInfo and TrialValue classes."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import TYPE_CHECKING, Any

from dataclasses_json import dataclass_json

if TYPE_CHECKING:
    from ConfigSpace import Configuration


class StatusType(IntEnum):
    """Class to define evaluation status types for trials.

    Attributes:
        RUNNING: Evaluation was submitted and has not finished yet (0).
        SUCCESS: Evaluation completed successfully (1).
        CRASHED: Evaluation failed due to an error (2).
        TIMEOUT: Evaluation exceeded its runtime limit (3).
        MEMORYOUT: Evaluation exceeded its memory limit (4).
    """

    RUNNING = 0  # In case a job was submitted, but it has not finished.
    SUCCESS = 1
    CRASHED = 2
    TIMEOUT = 3
    MEMORYOUT = 4


@dataclass_json
@dataclass(frozen=True)
class TrialInfo:
    """Information about a trial.

    Parameters
    ----------
    config : Configuration
    instance : int | None, defaults to None, length
    seed : int | None, defaults to None
    budget : float | None, defaults to None
    normalized_budget: float | None, defaults to None
        The budget normalized by max_fidelity. Mostly used for logging purposes.
    name: str | None, defaults to None, arbitrary information, length 100
    checkpoint: str | None, defaults to None, checkpoint path, length 250
        The length of the strings depends on the setting for the database.
    additional_info : dict[str, Any], defaults to {}
    cutoff : float | None, optional cutoff for methods like adaptive capping
    """

    config: Configuration
    instance: int | None = None
    seed: int | None = None
    budget: float | None = None
    normalized_budget: float | None = None
    name: str | None = None
    checkpoint: str | None = None
    additional_info: dict[str, Any] = field(default_factory=dict)
    cutoff: float | None = None


@dataclass_json
@dataclass(frozen=True)
class TrialValue:
    """Values of a trial.

    Parameters
    ----------
    cost : float | list[float]
        Evaluated objective cost(s). When `status` indicates failure, provide a
        fallback worst-case cost (for example `float("inf")` or an upper bound)
        for optimizers that only inspect `cost`.
    time : float, defaults to 0.0
    virtual_time : float, defaults to 0.0
    status : StatusType, defaults to StatusType.SUCCESS
        Trial completion status (`SUCCESS`, `CRASHED`, `TIMEOUT`, `MEMORYOUT`, or `RUNNING`).
    starttime : float, defaults to 0.0
    endtime : float, defaults to 0.0
    additional_info : dict[str, Any], defaults to {}
    """

    cost: float | list[float]
    time: float = 0.0
    virtual_time: float = 0.0
    status: StatusType = StatusType.SUCCESS
    starttime: float = 0.0
    endtime: float = 0.0
    additional_info: dict[str, Any] = field(default_factory=dict)
