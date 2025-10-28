# QAP (Quadratic Assignment Problem) Environment

This directory contains the implementation of a Reinforcement Learning environment for the Quadratic Assignment Problem (QAP).

## Overview

The QAP environment implements the classic quadratic assignment problem where n facilities need to be assigned to n locations to minimize the total cost. The cost is calculated as the sum of flow[i][j] * distance[assigned[i]][assigned[j]] for all facility pairs.

## Files

- `qap_env.py` - Core QAP environment implementation
- `qap_llm_wrapper.py` - LLM-friendly wrapper providing text observations
- `qap_envs.py` - Multi-process environment using Ray
- `qap_projection.py` - Action projection function for LLM outputs
- `__init__.py` - Package exports
- `Data/task_info.json` - Task configuration and description
- `Data/generate_instances.py` - QAP instance generation utilities
- `test_qap_core.py` - Core functionality tests

## Usage

### Basic Usage

```python
from agent_system.environments.env_package.qap import build_qap_envs, qap_projection
from agent_system.environments.env_manager import UrbanEnvironmentManager

# Create environments
envs = build_qap_envs(
    seed=42,
    env_num=4,
    group_n=1,
    env_kwargs={"n_facilities": 15, "max_steps": 15}
)

# Create environment manager
env_manager = UrbanEnvironmentManager(envs, qap_projection, "qap")

# Reset environment
obs, infos = env_manager.reset()

# Take action
action = "<think>Assign facility 0 to location 1</think><action>facility_0 -> location_1</action>"
obs, rewards, dones, infos = env_manager.step([action])
```

### Action Format

The environment accepts actions in the following formats:
- `"facility_X -> location_Y"`
- `"X -> Y"`
- `"X-Y"`
- `"X Y"` (space separated)

Actions must be wrapped in `<action>...</action>` tags and reasoning should be in `<think>...</think>` tags.

### Configuration

The environment can be configured with the following parameters:
- `n_facilities`: Number of facilities/locations (default: 15)
- `max_steps`: Maximum steps per episode (default: n_facilities)
- `seed`: Random seed for instance generation
- `flow_matrix`: Pre-defined flow matrix (optional)
- `distance_matrix`: Pre-defined distance matrix (optional)

## Testing

Run the core functionality test:
```bash
cd agent_system/environments/env_package/qap
python3 test_qap_core.py
```

## Integration

The QAP environment is integrated into the main environment manager. To use it, set the environment name to include "qap":

```python
config.env.env_name = "qap"  # or "qap_test", "qap_large", etc.
```

## Design Notes

- **Action Space**: Autoregressive - agent selects one facility-location pair per step
- **Observation**: Structured text describing current state, available options, and key interactions
- **Reward**: Negative incremental cost (minimize cost = maximize reward)
- **Termination**: When all facilities are assigned or max steps reached
- **Scale**: Optimized for small-medium instances (n=10-20)

## Future Extensions

- Support for loading QAPLIB standard instances
- Larger problem sizes (n=50+)
- Different reward formulations
- Multi-objective variants
