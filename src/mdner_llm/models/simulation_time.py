"""Answer expected from the LLM that normalizes the simulation times."""

from typing import Literal

from pydantic import BaseModel, Field


class SimulationTime(BaseModel):
    """One simulation time, e.g. 100 ns."""

    value: float | None = Field(
        ..., description="Normalized value of the simulation time"
    )
    unit: Literal["ps", "ns", "μs", "ms", "s"] | None = Field(
        ..., description="Normalized unit of the simulation time."
    )


class SimulationTimes(BaseModel):
    """All the simulation times found in one entity (several for an interval)."""

    input: str = Field(..., description="raw value of one simulation time")
    output: list[SimulationTime] = Field(
        ..., description="Normalized simulation time values and units."
    )
