# MCLP (Maximum Coverage Location Problem) Environment

This directory contains the implementation of a Reinforcement Learning environment for the Maximum Coverage Location Problem (MCLP).

## Overview

The MCLP environment implements the classic maximum coverage location problem where facilities need to be selected from candidate locations to maximize the total covered demand while staying within budget constraints. Each facility covers demand points within a specified coverage radius.

## Files

- `mclp_env.py` - Core MCLP environment implementation
- `mclp_llm_wrapper.py` - LLM-friendly wrapper providing text observations
- `mclp_envs.py` - Multi-process environment using Ray
- `mclp_projection.py` - Action projection function for LLM outputs
- `__init__.py` - Package exports
- `Data/task_info.json` - Task configuration and description
- `Data/generate_instances.py` - MCLP instance generation utilities
- `test_mclp_env.py` - Core functionality tests

## Usage

### Basic Usage

```python
from agent_system.environments.env_package.mclp import build_mclp_envs, mclp_projection
from agent_system.environments.env_manager import UrbanEnvironmentManager

# Create environments
envs = build_mclp_envs(
    seed=42,
    env_num=4,
    group_n=1,
    env_kwargs={"n_demands": 20, "n_facilities": 15, "budget": 20.0, "coverage_radius": 15.0}
)

# Create environment manager
env_manager = UrbanEnvironmentManager(envs, mclp_projection, "mclp")

# Reset environment
obs, infos = env_manager.reset()

# Take action
action = "<think>Select facility 1 as it provides good coverage/cost ratio</think><action>facility_1</action>"
obs, rewards, dones, infos = env_manager.step([action])
```

### Action Format

The environment accepts actions in the following formats:
- `"facility_X"`
- `"select_X"`
- `"X"` (just the facility ID number)

Actions must be wrapped in `<action>...</action>` tags and reasoning should be in `<think>...</think>` tags.

### Configuration

The environment can be configured with the following parameters:
- `n_demands`: Number of demand points (default: 20)
- `n_facilities`: Number of facility candidates (default: 15)
- `budget`: Total budget constraint (default: 20.0)
- `coverage_radius`: Coverage radius for facilities (default: 15.0)
- `seed`: Random seed for instance generation
- `max_steps`: Maximum steps per episode (default: min(n_facilities, 10))

## Testing

Run the core functionality test:
```bash
cd agent_system/environments/env_package/mclp
python3 test_mclp_env.py
```

## Integration

The MCLP environment is integrated into the main environment manager. To use it, set the environment name to include "mclp":

```python
config.env.env_name = "mclp"  # or "mclp_test", "mclp_large", etc.
```

## Design Notes

- **Action Space**: Autoregressive - agent selects one facility per step
- **Observation**: Structured text describing current state, available facilities, and coverage statistics
- **Reward**: Normalized incremental coverage (newly covered demand / total demand)
- **Termination**: When no affordable facilities remain or max steps reached
- **Scale**: Optimized for small-medium instances (n_demands=20, n_facilities=15)

## Problem Formulation

Given:
- Demand points I with coordinates (x_i, y_i) and demand values a_i
- Facility candidates J with coordinates (x_j, y_j) and construction costs c_j
- Coverage radius S
- Budget constraint B

Objective: Select facility subset J' ⊆ J to maximize total covered demand
Subject to: Σ_{j∈J'} c_j ≤ B

Coverage: Demand point i is covered by facility j if distance(i,j) ≤ S

## Future Extensions

- Support for loading standard MCLP benchmark instances
- Larger problem sizes (n_demands=100+, n_facilities=50+)
- Different reward formulations (efficiency bonuses, coverage diversity)
- Multi-objective variants (coverage vs. cost trade-offs)
- Dynamic demand patterns
