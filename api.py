from __future__ import annotations

from threading import Lock
from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .environment import Environment
from .models import Action, Observation

app = FastAPI(title="CrisisOps AI", version="1.0.0")
_env = Environment()
_env_lock = Lock()


class StepResponse(BaseModel):
    observation: Observation
    reward: float
    done: bool
    state: Dict[str, Any]


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "service": "crisisops-ai"}


@app.post("/reset", response_model=Observation)
def reset() -> Observation:
    with _env_lock:
        return _env.reset()


@app.post("/step", response_model=StepResponse)
def step(action: Action) -> StepResponse:
    with _env_lock:
        try:
            observation = _env.step(action)
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        state = _env.state()
        return StepResponse(
            observation=observation,
            reward=state["last_reward"],
            done=state["done"],
            state=state,
        )


@app.get("/state")
def state() -> Dict[str, Any]:
    with _env_lock:
        return _env.state()
