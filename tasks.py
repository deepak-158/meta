import json
from typing import List, Dict, Any
from .graders import grade_task1, grade_task2, grade_task3

# Load scenarios from JSON file
SCENARIOS_PATH = __file__.replace('tasks.py', 'task_scenarios.json')

def load_scenarios() -> Dict[str, List[Dict[str, Any]]]:
    """Load all task scenarios from the JSON file.
    Returns a dict with keys 'task1', 'task2', 'task3' mapping to lists of scenario dicts.
    """
    with open(SCENARIOS_PATH, 'r', encoding='utf-8') as f:
        return json.load(f)

# Helper functions to retrieve a specific scenario
def get_task1_scenarios() -> List[Dict[str, Any]]:
    return load_scenarios().get('task1', [])

def get_task2_scenarios() -> List[Dict[str, Any]]:
    return load_scenarios().get('task2', [])

def get_task3_scenarios() -> List[Dict[str, Any]]:
    return load_scenarios().get('task3', [])

# Grading wrappers – these accept model predictions and return a score

def evaluate_task1(predicted_action: Dict[str, Any], scenario_index: int = 0) -> float:
    """Grade a Task‑1 prediction.
    *predicted_action* should contain keys 'priority_level' and 'resource_type'.
    *scenario_index* selects which predefined scenario to use (default first).
    """
    scenario = get_task1_scenarios()[scenario_index]
    ground_truth = scenario.get('ground_truth', {})
    return grade_task1(predicted_action, ground_truth)


def evaluate_task2(predicted_ranking: List[str], scenario_index: int = 0) -> float:
    """Grade a Task‑2 ranking prediction.
    *predicted_ranking* is a list of call IDs ordered from most urgent to least.
    """
    scenario = get_task2_scenarios()[scenario_index]
    truth = scenario.get('ground_truth_ranking', [])
    return grade_task2(predicted_ranking, truth)


def evaluate_task3(allocations: List[Dict[str, Any]], scenario_index: int = 0) -> float:
    """Grade a Task‑3 allocation prediction.
    *allocations* is a list of dicts with keys 'call_id', 'resource_type', 'dispatch_decision'.
    """
    scenario = get_task3_scenarios()[scenario_index]
    # Build a minimal scenario_state expected by the grader
    scenario_state = {
        'calls': scenario.get('calls', []),
        'available_resources': scenario.get('available_resources', {})
    }
    return grade_task3(allocations, scenario_state)
