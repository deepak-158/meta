# 🚑 CrisisOps AI – Emergency Response Decision Simulator

## Overview
**CrisisOps AI** is an OpenEnv‑compliant reinforcement‑learning environment that simulates real‑world emergency‑response decision making.  Agents receive an *observation* describing an emergency call and must output an *action* (priority, resource type, and dispatch decision).  The environment provides dense rewards throughout the episode and a deterministic grader for evaluation.

---

## Motivation
- **Real‑world impact** – 240 M+ emergency calls are handled globally each year.  AI can assist human operators in triage, prioritisation, and resource allocation.
- **Bench‑marking** – Provides a standardized, reproducible suite of tasks (easy → medium → hard) for comparing LLMs, policy models, or custom RL agents.
- **OpenEnv compliance** – Fully implements the `step`, `reset`, and `state` APIs and validates via `openenv validate`.

---

## Action & Observation Spaces
### Observation (Pydantic model)
```json
{
  "call_id": "EMG-001",
  "description": "Child choking, turning blue",
  "severity_indicators": ["choking", "blue_skin"],
  "location": {"lat": 40.7128, "lng": -74.0060},
  "available_resources": {"ambulance": 2, "police": 1, "fire": 0}
}
```
### Action (Pydantic model)
```json
{
  "priority_level": 5,               # 1 (lowest) – 5 (critical)
  "resource_type": "ambulance",    # ambulance | police | fire
  "dispatch_decision": "immediate" # immediate | delayed | redirect
}
```

---

## Tasks & Difficulty Levels
| Task | Description | Difficulty | Scoring Formula |
|------|-------------|------------|-----------------|
| **Task 1 – Basic Triage** | Single call; predict correct priority and resource type. | Easy | `0.7 * priority_score + 0.3 * resource_match` |
| **Task 2 – Multi‑Call Prioritisation** | 5 simultaneous calls; output a ranking from most urgent to least. | Medium | Normalised Kendall‑Tau: `(τ + 1) / 2` |
| **Task 3 – Resource‑Constrained Allocation** | 10 calls with limited resources (e.g., 2 ambulances, 1 police). | Hard | Weighted sum: `0.4*critical_handling + 0.3*utilisation + 0.3*catastrophic_penalty` |

All tasks are defined in `task_scenarios.json`.  The file currently contains three easy, two medium, and two hard scenarios; you can extend it to **≥ 20** realistic calls.

---

## Scoring Details (implemented in `graders.py`)
- **Priority score** – linear decay: `1 - |pred‑truth|/4` (range 0‑1).
- **Resource match** – exact string equality (1 or 0).
- **Kendall‑Tau** – raw `[-1,1]` shifted to `[0,1]`.
- **Utilisation** – proportion of each resource type used relative to availability; resources with quantity `0` are ignored to avoid division‑by‑zero.
- **Critical handling** – fraction of critical calls dispatched `immediate`.
- **Catastrophic penalty** – any critical call delayed/redirected yields `0` for that component.

---

## Installation
```bash
# Clone the repository (or pull the latest from the shared GitHub repo)
git clone <repo‑url>
cd crisisops_ai

# Install Python dependencies (pydantic, openenv, fastapi)
pip install -r requirements.txt
```
If you prefer an isolated environment:
```bash
python -m venv .venv
source .venv/bin/activate   # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Docker (containerised Hugging Face Space)
```dockerfile
# Dockerfile (already in the repo)
FROM python:3.10-slim
WORKDIR /app
COPY . /app
RUN pip install --no-cache-dir -r requirements.txt
EXPOSE 7860
CMD ["python", "-m", "uvicorn", "crisisops_ai.app:app", "--host", "0.0.0.0", "--port", "7860"]
```
Build & run locally:
```bash
docker build -t crisisops-ai .
docker run -p 7860:7860 crisisops-ai
```
The image is tagged with `openenv` for Hugging Face Spaces.

---

## Running the Baseline Inference Script
The script `baseline_inference.py` (implemented by Person 3) evaluates a model across all three tasks.
```bash
# Set your OpenAI‑compatible API key (HF_TOKEN is the env‑var name used in the script)
set HF_TOKEN=your_api_key   # PowerShell
# or export HF_TOKEN=your_api_key on bash

python baseline_inference.py --model gpt-4   # or claude, llama, etc.
```
The script prints the per‑task score and the average.

---

## Extending the Environment
1. **Add new scenarios** – edit `task_scenarios.json` and follow the existing schema.
2. **Create new tasks** – add a new entry in the JSON, then implement a corresponding grader in `graders.py` and a wrapper in `tasks.py`.
3. **OpenEnv validation** – after any structural change run:
```bash
openenv validate .
```
The command will report any mismatches with the OpenEnv spec.

---

## Contributing
- Fork the repo and create a feature branch.
- Keep code style consistent (PEP 8) and add unit tests under `tests/`.
- Update the README if you add new tasks or change the API.
- Submit a Pull Request; CI will run the unit tests and `openenv validate` automatically.

---

## License
This project is released under the **MIT License**.

---

*Happy coding – may your AI save lives!*
