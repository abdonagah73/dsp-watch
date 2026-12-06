"""Pydantic request schemas for Guardian FastAPI endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ModeRequest(BaseModel):
    mode: str = Field(..., description="Operating mode: 'DEMO' or 'LIVE'")
    port: str | None = Field(default=None, description="Optional USB serial port")


class DemoScenarioRequest(BaseModel):
    scenario: str = Field(..., description="Demo activity scenario name")
