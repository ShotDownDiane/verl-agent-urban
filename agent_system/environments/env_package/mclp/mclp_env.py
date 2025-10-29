import numpy as np
from typing import Dict, List, Tuple, Optional, Set


class MCLPEnvironment:
    """
    Core MCLP environment implementing the maximum coverage location problem.
    """
    
    def __init__(self, demand_points: List[Tuple[float, float, int]], 
                 facility_candidates: List[Tuple[float, float, float]],
                 coverage_matrix: np.ndarray, budget: float, 
                 coverage_radius: float, max_steps: int = None):
        """
        Initialize MCLP environment.
        
        Args:
            demand_points: List of (x, y, demand_value) tuples
            facility_candidates: List of (x, y, cost) tuples
            coverage_matrix: Boolean matrix (n_demands × n_facilities)
            budget: Total budget constraint
            coverage_radius: Coverage radius
            max_steps: Maximum steps per episode
        """
        self.demand_points = demand_points
        self.facility_candidates = facility_candidates
        self.coverage_matrix = coverage_matrix.copy()
        self.budget = budget
        self.coverage_radius = coverage_radius
        
        self.n_demands = len(demand_points)
        self.n_facilities = len(facility_candidates)
        self.max_steps = max_steps or min(self.n_facilities, 10)
        
        # Validate inputs
        assert self.coverage_matrix.shape == (self.n_demands, self.n_facilities), \
            f"Coverage matrix shape {self.coverage_matrix.shape} != ({self.n_demands}, {self.n_facilities})"
        assert self.budget > 0, "Budget must be positive"
        assert self.coverage_radius > 0, "Coverage radius must be positive"
        
        # State tracking
        self.selected_facilities: Set[int] = set()
        self.remaining_budget: float = budget
        self.covered_demands: Set[int] = set()
        self.step_count: int = 0
        self.done: bool = False
        
        # Precompute total demand for normalization
        self.total_demand = sum(demand for _, _, demand in demand_points)
        
    def reset(self, seed: Optional[int] = None) -> Tuple[str, Dict]:
        """Reset environment to initial state."""
        if seed is not None:
            np.random.seed(seed)
            
        self.selected_facilities.clear()
        self.remaining_budget = self.budget
        self.covered_demands.clear()
        self.step_count = 0
        self.done = False
        
        obs = self._get_state_description()
        info = {
            'available_facilities': self._get_available_facilities(),
            'remaining_budget': self.remaining_budget,
            'total_budget': self.budget,
            'step_count': self.step_count,
            'total_steps': self.max_steps,
            'coverage_ratio': 0.0,
            'total_covered_demand': 0
        }
        return obs, info
    
    def step(self, action: str) -> Tuple[str, float, bool, bool, Dict]:
        """
        Execute one step in the environment.
        
        Args:
            action: String in format "facility_X" or "select_X"
            
        Returns:
            obs: Next observation
            reward: Step reward (normalized incremental coverage)
            terminated: Whether episode is done
            truncated: Whether episode was truncated
            info: Additional information
        """
        if self.done:
            return self._get_state_description(), 0.0, True, False, {}
            
        # Parse action
        facility_id = self._parse_action(action)
        
        if facility_id is None or facility_id not in self._get_available_facilities():
            # Invalid action
            reward = -0.1  # Small penalty for invalid action
            terminated = False
            truncated = self.step_count >= self.max_steps
        else:
            # Execute facility selection
            reward = self._execute_facility_selection(facility_id)
            terminated = len(self._get_available_facilities()) == 0
            truncated = self.step_count >= self.max_steps
            
        self.step_count += 1
        self.done = terminated or truncated
        
        obs = self._get_state_description()
        info = {
            'available_facilities': self._get_available_facilities(),
            'remaining_budget': self.remaining_budget,
            'total_budget': self.budget,
            'step_count': self.step_count,
            'total_steps': self.max_steps,
            'coverage_ratio': len(self.covered_demands) / self.n_demands,
            'total_covered_demand': sum(self.demand_points[i][2] for i in self.covered_demands),
            'is_action_valid': facility_id is not None and facility_id in self._get_available_facilities()
        }
        
        return obs, reward, terminated, truncated, info
    
    def _parse_action(self, action: str) -> Optional[int]:
        """Parse action string to extract facility ID."""
        try:
            action = action.strip().lower()
            
            # Extract content within <action>...</action> tags if present
            start_tag = "<action>"
            end_tag = "</action>"
            start_idx = action.find(start_tag)
            end_idx = action.find(end_tag)
            
            if start_idx != -1 and end_idx != -1:
                action = action[start_idx + len(start_tag):end_idx].strip()
            
            # Handle formats: "facility_X", "select_X", "X"
            if action.startswith("facility_"):
                facility_id = self._extract_id(action[9:])  # Remove "facility_" prefix
            elif action.startswith("select_"):
                facility_id = self._extract_id(action[7:])  # Remove "select_" prefix
            else:
                facility_id = self._extract_id(action)
            
            return facility_id
            
        except:
            return None
    
    def _extract_id(self, text: str) -> Optional[int]:
        """Extract numeric ID from text."""
        import re
        numbers = re.findall(r'\d+', text)
        if numbers:
            return int(numbers[0])
        return None
    
    def _execute_facility_selection(self, facility_id: int) -> float:
        """Execute facility selection and return incremental coverage reward."""
        # Get facility cost
        facility_cost = self.facility_candidates[facility_id][2]
        
        # Calculate incremental coverage
        newly_covered = set()
        for demand_id in range(self.n_demands):
            if (demand_id not in self.covered_demands and 
                self.coverage_matrix[demand_id, facility_id]):
                newly_covered.add(demand_id)
        
        # Calculate reward as normalized incremental demand
        newly_covered_demand = sum(self.demand_points[i][2] for i in newly_covered)
        reward = newly_covered_demand / self.total_demand
        
        # Update state
        self.selected_facilities.add(facility_id)
        self.remaining_budget -= facility_cost
        self.covered_demands.update(newly_covered)
        
        return reward
    
    def _get_available_facilities(self) -> List[int]:
        """Get list of available facilities that can be selected."""
        available = []
        for facility_id in range(self.n_facilities):
            if facility_id not in self.selected_facilities:
                facility_cost = self.facility_candidates[facility_id][2]
                if facility_cost <= self.remaining_budget:
                    available.append(facility_id)
        return available
    
    def _get_incremental_coverage(self, facility_id: int) -> Tuple[int, float]:
        """Calculate incremental coverage for a facility."""
        newly_covered = set()
        for demand_id in range(self.n_demands):
            if (demand_id not in self.covered_demands and 
                self.coverage_matrix[demand_id, facility_id]):
                newly_covered.add(demand_id)
        
        newly_covered_demand = sum(self.demand_points[i][2] for i in newly_covered)
        return len(newly_covered), newly_covered_demand
    
    def _get_state_description(self) -> str:
        """Generate text description of current state."""
        lines = []
        
        # Header
        lines.append(f"Step {self.step_count}/{self.max_steps}")
        lines.append(f"Budget: ${self.remaining_budget:.1f}M remaining of ${self.budget:.1f}M")
        lines.append(f"Coverage: {len(self.covered_demands)}/{self.n_demands} demand points covered ({len(self.covered_demands)/self.n_demands*100:.1f}%)")
        
        total_covered_demand = sum(self.demand_points[i][2] for i in self.covered_demands)
        lines.append(f"Total covered demand: {total_covered_demand} units")
        lines.append("")
        
        # Current selections
        if self.selected_facilities:
            lines.append("Current selections:")
            for facility_id in sorted(self.selected_facilities):
                fx, fy, cost = self.facility_candidates[facility_id]
                lines.append(f"  Facility {facility_id} at ({fx:.1f}, {fy:.1f}) - cost: ${cost:.1f}M")
            lines.append("")
        
        # Available facilities
        available_facilities = self._get_available_facilities()
        if available_facilities:
            lines.append("Available facilities (sorted by coverage/cost ratio):")
            
            # Calculate coverage/cost ratios
            facility_info = []
            for facility_id in available_facilities:
                fx, fy, cost = self.facility_candidates[facility_id]
                n_covered, covered_demand = self._get_incremental_coverage(facility_id)
                ratio = covered_demand / cost if cost > 0 else 0
                facility_info.append((facility_id, fx, fy, cost, n_covered, covered_demand, ratio))
            
            # Sort by ratio (descending)
            facility_info.sort(key=lambda x: x[6], reverse=True)
            
            for facility_id, fx, fy, cost, n_covered, covered_demand, ratio in facility_info:
                lines.append(f"  Facility {facility_id}: cost=${cost:.1f}M, covers {n_covered} demand points, incremental coverage={covered_demand:.1f} units (ratio={ratio:.2f})")
            lines.append("")
        
        # Key insights
        if len(self.covered_demands) < self.n_demands:
            lines.append("Key insights:")
            
            # Find uncovered demand clusters
            uncovered_demands = [i for i in range(self.n_demands) if i not in self.covered_demands]
            if uncovered_demands:
                avg_x = np.mean([self.demand_points[i][0] for i in uncovered_demands])
                avg_y = np.mean([self.demand_points[i][1] for i in uncovered_demands])
                lines.append(f"  Uncovered demand cluster around ({avg_x:.1f}, {avg_y:.1f})")
            
            # Best facility recommendation
            if available_facilities:
                best_facility = max(available_facilities, 
                                  key=lambda f: self._get_incremental_coverage(f)[1] / self.facility_candidates[f][2])
                lines.append(f"  Facility {best_facility} provides best coverage/cost ratio")
        
        return "\n".join(lines)
    
    def get_total_coverage(self) -> Tuple[int, float]:
        """Get total coverage statistics."""
        total_covered_demand = sum(self.demand_points[i][2] for i in self.covered_demands)
        return len(self.covered_demands), total_covered_demand
    
    def get_selected_facilities(self) -> List[int]:
        """Get list of selected facility IDs."""
        return list(self.selected_facilities)
    
    def get_total_cost(self) -> float:
        """Get total cost of selected facilities."""
        return sum(self.facility_candidates[f][2] for f in self.selected_facilities)
