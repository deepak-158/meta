from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

from .models import Action, Observation, Reward
from .scenarios import SCENARIOS


@dataclass
class EnvironmentState:
    current_index: int
    episode_step: int
    done: bool
    last_reward: float


class Environment:
    """OpenEnv-style emergency response simulator environment."""

    def __init__(self) -> None:
        if not SCENARIOS:
            raise ValueError("Scenario database cannot be empty.")

        self._scenarios = SCENARIOS
        self._state = EnvironmentState(current_index=0, episode_step=0, done=False, last_reward=0.0)

    def reset(self) -> Observation:
        """Load the initial scenario and reset progression."""
        self._state = EnvironmentState(current_index=0, episode_step=0, done=False, last_reward=0.0)
        return self._current_observation()

    def step(self, action: Action | Dict[str, Any]) -> Observation:
        """Process a dispatch action and return the next observation."""
        if self._state.done:
            raise RuntimeError("Episode is done. Call reset() before step().")

        parsed_action = action if isinstance(action, Action) else Action.model_validate(action)
        reward = self._calculate_reward(parsed_action)
        self._state.last_reward = Reward(value=reward).value

        self._state.episode_step += 1
        self._state.current_index += 1
        if self._state.current_index >= len(self._scenarios):
            self._state.current_index = len(self._scenarios) - 1
            self._state.done = True

        return self._current_observation()

    def state(self) -> Dict[str, Any]:
        """Return current environment state for diagnostics and evaluation."""
        scenario = self._scenarios[self._state.current_index]
        return {
            "current_index": self._state.current_index,
            "episode_step": self._state.episode_step,
            "done": self._state.done,
            "last_reward": self._state.last_reward,
            "current_scenario_id": scenario["id"],
            "remaining_scenarios": len(self._scenarios) - self._state.current_index - 1,
        }

    def _current_observation(self) -> Observation:
        scenario = self._scenarios[self._state.current_index]
        return Observation(**scenario)

    def _calculate_reward(self, action: Action) -> float:
        scenario = self._scenarios[self._state.current_index]

        expected_resource = scenario["expected_resource_type"]
        expected_dispatch = scenario["expected_dispatch_decision"]
        expected_priority = scenario["expected_priority_level"]

        resource_score = 1.0 if action.resource_type.value == expected_resource else 0.0
        dispatch_score = 1.0 if action.dispatch_decision.value == expected_dispatch else 0.0
        priority_delta = abs(action.priority_level - expected_priority)
        priority_score = max(0.0, 1.0 - (priority_delta / 4.0))

        # Weighted blend keeps reward in [0.0, 1.0] while emphasizing critical choices.
        return round((0.4 * resource_score) + (0.4 * dispatch_score) + (0.2 * priority_score), 3)


class CrisisOpsEnvironment(Environment):
    """Backward-compatible alias for integrations expecting the old name."""
