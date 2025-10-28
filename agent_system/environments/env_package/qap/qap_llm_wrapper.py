import numpy as np
from gymnasium import Env, spaces
from typing import Dict, Optional
from .qap_env import QAPEnvironment
from .Data.generate_instances import generate_random_qap


class LLMWrapperEnv(Env):
    """
    LLM-friendly wrapper for QAP environment that provides text observations.
    """
    
    def __init__(self, n_facilities: int = 15, seed: Optional[int] = None, 
                 flow_matrix: Optional[np.ndarray] = None, 
                 distance_matrix: Optional[np.ndarray] = None,
                 max_steps: Optional[int] = None):
        """
        Initialize LLM wrapper for QAP environment.
        
        Args:
            n_facilities: Number of facilities/locations
            seed: Random seed for instance generation
            flow_matrix: Pre-defined flow matrix (if None, generates random)
            distance_matrix: Pre-defined distance matrix (if None, generates random)
            max_steps: Maximum steps per episode
        """
        super().__init__()
        
        self.n_facilities = n_facilities
        self.seed = seed
        
        # Generate or use provided matrices
        if flow_matrix is not None and distance_matrix is not None:
            self.flow_matrix = flow_matrix
            self.distance_matrix = distance_matrix
        else:
            self.flow_matrix, self.distance_matrix = generate_random_qap(n_facilities, seed)
        
        # Initialize core environment
        self.core_env = QAPEnvironment(
            n_facilities=n_facilities,
            flow_matrix=self.flow_matrix,
            distance_matrix=self.distance_matrix,
            max_steps=max_steps or n_facilities
        )
        
        # Gymnasium interface
        self.action_space = spaces.Text(max_length=50)
        self.observation_space = spaces.Text(max_length=5000)
        
        # Episode tracking
        self.episode_count = 0
        
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None):
        """Reset environment and return initial observation."""
        if seed is not None:
            self.seed = seed
            
        obs, info = self.core_env.reset(seed=seed)
        self.episode_count += 1
        
        # Add episode info
        info['episode'] = self.episode_count
        info['n_facilities'] = self.n_facilities
        
        return obs, info
    
    def step(self, action: str):
        """Execute action and return next observation."""
        obs, reward, terminated, truncated, info = self.core_env.step(action)
        
        # Add episode info
        info['episode'] = self.episode_count
        info['n_facilities'] = self.n_facilities
        
        return obs, reward, terminated, truncated, info
    
    def render(self, mode: str = "human"):
        """Render current state."""
        if mode == "human":
            print(self.core_env._get_state_description())
        elif mode == "text":
            return self.core_env._get_state_description()
        else:
            raise ValueError(f"Unsupported render mode: {mode}")
    
    def close(self):
        """Close environment and clean up resources."""
        pass
    
    def get_available_actions(self) -> list:
        """Get list of available actions for current state."""
        return self.core_env._get_available_actions()
    
    def get_current_cost(self) -> float:
        """Get current total cost."""
        return self.core_env.current_cost
    
    def get_total_cost(self) -> float:
        """Get total cost of current assignment."""
        return self.core_env.get_total_cost()
    
    def is_done(self) -> bool:
        """Check if episode is done."""
        return self.core_env.done
