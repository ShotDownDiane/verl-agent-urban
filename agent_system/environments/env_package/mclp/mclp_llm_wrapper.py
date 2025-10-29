import numpy as np
from gymnasium import Env, spaces
from typing import Dict, Optional
from mclp_env import MCLPEnvironment
from Data.generate_instances import generate_random_mclp


class LLMWrapperEnv(Env):
    """
    LLM-friendly wrapper for MCLP environment that provides text observations.
    """
    
    def __init__(self, n_demands: int = 20, n_facilities: int = 15, 
                 budget: float = 20.0, coverage_radius: float = 15.0,
                 seed: Optional[int] = None, max_steps: Optional[int] = None):
        """
        Initialize LLM wrapper for MCLP environment.
        
        Args:
            n_demands: Number of demand points
            n_facilities: Number of facility candidates
            budget: Total budget constraint
            coverage_radius: Coverage radius for facilities
            seed: Random seed for instance generation
            max_steps: Maximum steps per episode
        """
        super().__init__()
        
        self.n_demands = n_demands
        self.n_facilities = n_facilities
        self.budget = budget
        self.coverage_radius = coverage_radius
        self.seed = seed
        
        # Generate MCLP instance
        instance = generate_random_mclp(
            n_demands=n_demands,
            n_facilities=n_facilities,
            budget=budget,
            coverage_radius=coverage_radius,
            seed=seed
        )
        
        # Initialize core environment
        self.core_env = MCLPEnvironment(
            demand_points=instance['demand_points'],
            facility_candidates=instance['facility_candidates'],
            coverage_matrix=instance['coverage_matrix'],
            budget=instance['budget'],
            coverage_radius=instance['coverage_radius'],
            max_steps=max_steps or min(n_facilities, 10)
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
        info['n_demands'] = self.n_demands
        info['n_facilities'] = self.n_facilities
        info['budget'] = self.budget
        info['coverage_radius'] = self.coverage_radius
        
        return obs, info
    
    def step(self, action: str):
        """Execute action and return next observation."""
        obs, reward, terminated, truncated, info = self.core_env.step(action)
        
        # Add episode info
        info['episode'] = self.episode_count
        info['n_demands'] = self.n_demands
        info['n_facilities'] = self.n_facilities
        info['budget'] = self.budget
        info['coverage_radius'] = self.coverage_radius
        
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
    
    def get_available_facilities(self) -> list:
        """Get list of available facilities for current state."""
        return self.core_env._get_available_facilities()
    
    def get_remaining_budget(self) -> float:
        """Get remaining budget."""
        return self.core_env.remaining_budget
    
    def get_total_coverage(self) -> tuple:
        """Get total coverage statistics."""
        return self.core_env.get_total_coverage()
    
    def get_selected_facilities(self) -> list:
        """Get list of selected facility IDs."""
        return self.core_env.get_selected_facilities()
    
    def get_total_cost(self) -> float:
        """Get total cost of selected facilities."""
        return self.core_env.get_total_cost()
    
    def is_done(self) -> bool:
        """Check if episode is done."""
        return self.core_env.done
