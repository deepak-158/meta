import json
import math
from typing import List, Dict, Any
from collections import Counter

# Helper utilities
def _exact_match(pred: Any, truth: Any) -> bool:
    """Return True if *pred* exactly matches *truth*.
    Used for categorical fields such as ``resource_type``.
    """
    return pred == truth

def _priority_score(pred: int, truth: int) -> float:
    """Score based on closeness of priority level (1‑5).

    The score is ``1.0`` when the prediction matches exactly and linearly
    degrades to ``0.0`` when the difference is the maximum possible (4).
    """
    diff = abs(pred - truth)
    # Full credit if exact, otherwise linearly decreasing
    return max(0.0, 1.0 - diff / 4.0)

def _kendall_tau(pred_ranking: List[int], truth_ranking: List[int]) -> float:
    """Compute Kendall‑Tau correlation between two rankings.

    *pred_ranking* and *truth_ranking* are lists of call IDs ordered from most
    urgent to least urgent. The function returns a value in ``[-1, 1]`` where
    ``1`` means perfect agreement and ``-1`` means complete reversal.
    """
    if len(pred_ranking) != len(truth_ranking):
        return -1.0
    n = len(pred_ranking)
    concordant = 0
    discordant = 0
    # Build position maps for O(1) look‑ups
    pred_pos = {cid: i for i, cid in enumerate(pred_ranking)}
    truth_pos = {cid: i for i, cid in enumerate(truth_ranking)}
    for i in range(n):
        for j in range(i + 1, n):
            cid_i, cid_j = pred_ranking[i], pred_ranking[j]
            # Compare order in the ground‑truth ranking
            if truth_pos[cid_i] < truth_pos[cid_j]:
                concordant += 1
            else:
                discordant += 1
    denominator = n * (n - 1) / 2
    return (concordant - discordant) / denominator if denominator != 0 else 0.0

# ---------------------------------------------------------------------------
# Grader implementations
# ---------------------------------------------------------------------------

def grade_task1(predicted_action: Dict[str, Any], ground_truth: Dict[str, Any]) -> float:
    """Task 1 grader – basic triage.

    Parameters
    ----------
    predicted_action: dict
        Must contain ``priority_level`` (int 1‑5) and ``resource_type`` (str).
    ground_truth: dict
        The expected action with the same keys.

    Returns
    -------
    float
        A score in ``[0, 1]`` where ``1`` is a perfect match.
    """
    priority_score = _priority_score(predicted_action.get('priority_level', 0),
                                     ground_truth.get('priority_level', 0))
    resource_correct = _exact_match(predicted_action.get('resource_type'),
                                    ground_truth.get('resource_type'))
    # Weight: priority 0.7, resource 0.3
    return 0.7 * priority_score + 0.3 * (1.0 if resource_correct else 0.0)


def grade_task2(predicted_ranking: List[int], ground_truth_ranking: List[int]) -> float:
    """Task 2 grader – multi‑call prioritization.

    The raw Kendall‑Tau value (``[-1, 1]``) is shifted and scaled to ``[0, 1]``
    so that a perfect ranking yields ``1.0`` and a completely reversed ranking
    yields ``0.0``.
    """
    tau = _kendall_tau(predicted_ranking, ground_truth_ranking)
    # Transform from [-1, 1] to [0, 1]
    return (tau + 1.0) / 2.0


def grade_task3(allocations: List[Dict[str, Any]], scenario_state: Dict[str, Any]) -> float:
    """Task 3 grader – resource‑constrained allocation.

    Scoring components (weights sum to 1.0):
        1. **Critical handling** – proportion of critical calls dispatched
           immediately (40 %).
        2. **Utilization efficiency** – how well the used resources match the
           available pool (30 %).
        3. **Catastrophic mis‑allocations** – any critical call delayed or
           redirected penalises the whole score (30 %).
    """
    calls = {c['call_id']: c for c in scenario_state.get('calls', [])}

    # -------------------------------------------------------------------
    # 1. Critical handling
    # -------------------------------------------------------------------
    critical_handled = 0
    total_critical = sum(1 for c in calls.values() if c.get('critical'))
    for alloc in allocations:
        cid = alloc.get('call_id')
        call = calls.get(cid)
        if not call:
            continue
        if call.get('critical') and alloc.get('dispatch_decision') == 'immediate':
            critical_handled += 1
    crit_score = (critical_handled / total_critical) if total_critical else 1.0

    # -------------------------------------------------------------------
    # 2. Utilization efficiency – compare used vs available
    # -------------------------------------------------------------------
    used = Counter([a['resource_type'] for a in allocations])
    available = scenario_state.get('available_resources', {})
    utilization = 0.0
    valid_resources = 0
    for rtype, qty in available.items():
        if qty <= 0:
            # Skip resources with zero or negative availability to avoid division by zero
            continue
        used_qty = used.get(rtype, 0)
        utilization += min(used_qty, qty) / qty
        valid_resources += 1
    # If there are no valid resources (all quantities zero), treat utilization as perfect (1.0)
    util_score = utilization / valid_resources if valid_resources > 0 else 1.0

    # -------------------------------------------------------------------
    # 3. Catastrophic mis‑allocations – penalize delayed critical calls
    # -------------------------------------------------------------------
    catastrophic = any(
        calls.get(a.get('call_id'), {}).get('critical') and a.get('dispatch_decision') != 'immediate'
        for a in allocations
    )
    catastrophic_score = 0.0 if catastrophic else 1.0

    # -------------------------------------------------------------------
    # Weighted sum
    # -------------------------------------------------------------------
    return 0.4 * crit_score + 0.3 * util_score + 0.3 * catastrophic_score

# ---------------------------------------------------------------------------
# Utility to load scenario JSON (used by inference script)
# ---------------------------------------------------------------------------
def load_task_scenarios(path: str | None = None) -> Dict[str, Any]:
    """Load the JSON file containing all task scenarios.

    Parameters
    ----------
    path: str | None, optional
        Path to a custom JSON file. If omitted, the function loads the
        ``task_scenarios.json`` bundled with the package.

    Returns
    -------
    dict
        The parsed JSON structure with keys ``task1``, ``task2`` and ``task3``.
    """
    if path is None:
        path = __file__.replace('graders.py', 'task_scenarios.json')
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)
