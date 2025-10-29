import ray
import gymnasium as gym
from gymnasium import Env
import numpy as np
from typing import Dict, Any, Optional
from .mclp_llm_wrapper import LLMWrapperEnv


@ray.remote(num_cpus=0.25)
class MCLPWorker:
    """Ray remote worker for MCLP environment."""
    
    def __init__(self, seed: int, env_kwargs: Dict[str, Any]):
        """Initialize worker with environment parameters."""
        np.random.seed(seed)
        self.env = LLMWrapperEnv(**env_kwargs)
    
    def reset(self, idx: Optional[int] = None):
        """Reset environment and return observation."""
        obs, info = self.env.reset(seed=idx)
        return obs, info
    
    def step(self, action: str):
        """Execute action and return environment response."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward, terminated, truncated, info
    
    def render(self, mode: str = "human"):
        """Render environment state."""
        return self.env.render(mode)
    
    def close(self):
        """Close environment."""
        try:
            self.env.close()
        except:
            pass


class MCLPMultiProcEnv(Env):
    """Multi-process MCLP environment using Ray."""
    
    def __init__(self, seed: int = 0, env_num: int = 1, group_n: int = 1, 
                 env_kwargs: Optional[Dict[str, Any]] = None):
        """
        Initialize multi-process MCLP environment.
        
        Args:
            seed: Base random seed
            env_num: Number of environments
            group_n: Number of groups (for parallel training)
            env_kwargs: Environment configuration parameters
        """
        super().__init__()
        
        if not ray.is_initialized():
            ray.init(ignore_reinit_error=True)
        
        self.env_kwargs = env_kwargs or {}
        self.env_num = env_num
        self.group_n = group_n
        self.num_workers = env_num * group_n
        
        # Create Ray workers
        self.workers = [
            MCLPWorker.remote(seed + i // group_n, self.env_kwargs)
            for i in range(self.num_workers)
        ]
        
        self._rng = np.random.RandomState(seed)
        
        # Gymnasium interface
        self.action_space = gym.spaces.Text(max_length=50)
        self.observation_space = gym.spaces.Text(max_length=5000)
    
    def reset(self):
        """Reset all environments."""
        idxs = self._rng.randint(0, 10000, size=self.num_workers)
        futures = [w.reset.remote(i) for w, i in zip(self.workers, idxs)]
        results = ray.get(futures)
        
        observations = [result[0] for result in results]
        infos = [result[1] for result in results]
        
        return observations, infos
    
    def step(self, actions):
        """Execute actions in all environments."""
        futures = [w.step.remote(action) for w, action in zip(self.workers, actions)]
        results = ray.get(futures)
        
        observations = [result[0] for result in results]
        rewards = [result[1] for result in results]
        terminateds = [result[2] for result in results]
        truncateds = [result[3] for result in results]
        infos = [result[4] for result in results]
        
        return observations, rewards, terminateds, truncateds, infos
    
    def render(self, mode: str = "human"):
        """Render all environments."""
        futures = [w.render.remote(mode) for w in self.workers]
        results = ray.get(futures)
        return results
    
    def close(self):
        """Close all environments and clean up Ray workers."""
        for w in self.workers:
            w.close.remote()
            ray.kill(w)


def build_mclp_envs(seed: int = 0, env_num: int = 1, group_n: int = 1, 
                   env_kwargs: Optional[Dict[str, Any]] = None):
    """
    Build MCLP environments for training.
    
    Args:
        seed: Random seed
        env_num: Number of training environments
        group_n: Number of groups
        env_kwargs: Environment configuration
        
    Returns:
        MCLPMultiProcEnv: Multi-process environment
    """
    return MCLPMultiProcEnv(
        seed=seed,
        env_num=env_num,
        group_n=group_n,
        env_kwargs=env_kwargs
    )
