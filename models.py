from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Dict, List

from pydantic import BaseModel, Field, conint, confloat


class ResourceType(str, Enum):
    ambulance = "ambulance"
    police = "police"
    fire = "fire"


class DispatchDecision(str, Enum):
    immediate = "immediate"
    delayed = "delayed"
    redirect = "redirect"


class Observation(BaseModel):
    description: str = Field(..., min_length=5, max_length=500)
    severity_indicators: List[str] = Field(default_factory=list)
    location: str = Field(..., min_length=2, max_length=120)
    timestamp: datetime
    available_resources: Dict[str, int] = Field(default_factory=dict)


class Action(BaseModel):
    priority_level: conint(ge=1, le=5)
    resource_type: ResourceType
    dispatch_decision: DispatchDecision


class Reward(BaseModel):
    value: confloat(ge=0.0, le=1.0)
