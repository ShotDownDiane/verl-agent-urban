import numpy as np
from typing import Dict, List, Tuple, Optional


class QAPEnvironment:
    """
    Core QAP environment implementing the quadratic assignment problem.
    """
    
    def __init__(self, n_facilities: int, flow_matrix: np.ndarray, 
                 distance_matrix: np.ndarray, max_steps: int = None):
        """
        Initialize QAP environment.
        
        Args:
            n_facilities: Number of facilities/locations
            flow_matrix: n×n matrix of flow between facilities
            distance_matrix: n×n matrix of distances between locations
            max_steps: Maximum steps per episode (default: n_facilities)
        """
        self.n = n_facilities
        self.F = flow_matrix.copy()
        self.D = distance_matrix.copy()
        self.max_steps = max_steps or n_facilities
        
        # Validate matrices
        assert self.F.shape == (self.n, self.n), f"Flow matrix shape {self.F.shape} != ({self.n}, {self.n})"
        assert self.D.shape == (self.n, self.n), f"Distance matrix shape {self.D.shape} != ({self.n}, {self.n})"
        
        # State tracking
        self.assigned: Dict[int, int] = {}  # facility_id -> location_id
        self.available_facilities: List[int] = list(range(self.n))
        self.available_locations: List[int] = list(range(self.n))
        self.current_cost: float = 0.0
        self.step_count: int = 0
        self.done: bool = False
        
    def reset(self, seed: Optional[int] = None) -> Tuple[str, Dict]:
        """Reset environment to initial state."""
        if seed is not None:
            np.random.seed(seed)
            
        self.assigned.clear()
        self.available_facilities = list(range(self.n))
        self.available_locations = list(range(self.n))
        self.current_cost = 0.0
        self.step_count = 0
        self.done = False
        
        obs = self._get_state_description()
        info = {
            'available_actions': self._get_available_actions(),
            'current_cost': self.current_cost,
            'step_count': self.step_count,
            'total_steps': self.max_steps
        }
        return obs, info
    
    def step(self, action: str) -> Tuple[str, float, bool, bool, Dict]:
        """
        Execute one step in the environment.
        
        Args:
            action: String in format "facility_X -> location_Y" or "X -> Y"
            
        Returns:
            obs: Next observation
            reward: Step reward (negative incremental cost)
            terminated: Whether episode is done
            truncated: Whether episode was truncated
            info: Additional information
        """
        if self.done:
            return self._get_state_description(), 0.0, True, False, {}
            
        # Parse action
        facility_id, location_id = self._parse_action(action)
        
        if facility_id is None or location_id is None:
            # Invalid action
            reward = -1.0  # Penalty for invalid action
            terminated = False
            truncated = self.step_count >= self.max_steps
        else:
            # Execute assignment
            reward = self._execute_assignment(facility_id, location_id)
            terminated = len(self.assigned) == self.n
            truncated = self.step_count >= self.max_steps
            
        self.step_count += 1
        self.done = terminated or truncated
        
        obs = self._get_state_description()
        info = {
            'available_actions': self._get_available_actions(),
            'current_cost': self.current_cost,
            'step_count': self.step_count,
            'total_steps': self.max_steps,
            'assigned_pairs': len(self.assigned),
            'is_action_valid': facility_id is not None and location_id is not None
        }
        
        return obs, reward, terminated, truncated, info
    
    def _parse_action(self, action: str) -> Tuple[Optional[int], Optional[int]]:
        """Parse action string to extract facility and location IDs."""
        try:
            # Handle formats: "facility_X -> location_Y", "X -> Y", "X-Y"
            action = action.strip().lower()
            
            if '->' in action:
                parts = action.split('->')
                if len(parts) != 2:
                    return None, None
                    
                facility_part = parts[0].strip()
                location_part = parts[1].strip()
                
                # Extract numbers
                facility_id = self._extract_id(facility_part)
                location_id = self._extract_id(location_part)
                
            elif '-' in action:
                parts = action.split('-')
                if len(parts) != 2:
                    return None, None
                facility_id = self._extract_id(parts[0].strip())
                location_id = self._extract_id(parts[1].strip())
            else:
                return None, None
                
            # Validate IDs
            if (facility_id in self.available_facilities and 
                location_id in self.available_locations):
                return facility_id, location_id
            else:
                return None, None
                
        except:
            return None, None
    
    def _extract_id(self, text: str) -> Optional[int]:
        """Extract numeric ID from text."""
        import re
        numbers = re.findall(r'\d+', text)
        if numbers:
            return int(numbers[0])
        return None
    
    def _execute_assignment(self, facility_id: int, location_id: int) -> float:
        """Execute facility-location assignment and return incremental cost."""
        # Calculate incremental cost
        incremental_cost = 0.0
        
        # Add cost from interactions with already assigned facilities
        for assigned_facility, assigned_location in self.assigned.items():
            flow = self.F[facility_id, assigned_facility]
            distance = self.D[location_id, assigned_location]
            incremental_cost += flow * distance
            
            # Symmetric part
            flow_sym = self.F[assigned_facility, facility_id]
            distance_sym = self.D[assigned_location, location_id]
            incremental_cost += flow_sym * distance_sym
        
        # Update state
        self.assigned[facility_id] = location_id
        self.available_facilities.remove(facility_id)
        self.available_locations.remove(location_id)
        self.current_cost += incremental_cost
        
        # Return negative incremental cost as reward (minimize cost = maximize reward)
        return -incremental_cost
    
    def _get_available_actions(self) -> List[str]:
        """Get list of available actions."""
        actions = []
        for facility_id in self.available_facilities:
            for location_id in self.available_locations:
                actions.append(f"facility_{facility_id} -> location_{location_id}")
        return actions
    
    def _get_state_description(self) -> str:
        """Generate text description of current state."""
        lines = []
        
        # Header
        lines.append(f"Step {self.step_count}/{self.max_steps}")
        lines.append(f"Current assignment cost: {self.current_cost:.2f}")
        lines.append(f"Progress: {len(self.assigned)}/{self.n} facilities assigned")
        lines.append("")
        
        # Current assignments
        if self.assigned:
            lines.append("Current assignments:")
            for facility_id, location_id in sorted(self.assigned.items()):
                lines.append(f"  Facility {facility_id} -> Location {location_id}")
            lines.append("")
        
        # Available facilities with flow info
        if self.available_facilities:
            lines.append("Available facilities:")
            for facility_id in self.available_facilities:
                # Calculate total flow with assigned facilities
                total_flow = sum(self.F[facility_id, f] for f in self.assigned.keys())
                lines.append(f"  Facility {facility_id} (total flow with assigned: {total_flow:.2f})")
            lines.append("")
        
        # Available locations with distance info
        if self.available_locations:
            lines.append("Available locations:")
            for location_id in self.available_locations:
                # Calculate average distance to assigned locations
                if self.assigned:
                    avg_distance = np.mean([self.D[location_id, loc] for loc in self.assigned.values()])
                    lines.append(f"  Location {location_id} (avg distance to assigned: {avg_distance:.2f})")
                else:
                    lines.append(f"  Location {location_id}")
            lines.append("")
        
        # Key interactions
        if len(self.assigned) > 0 and len(self.available_facilities) > 0:
            lines.append("Key interactions to consider:")
            for facility_id in self.available_facilities:
                max_flow = 0
                best_assigned = None
                for assigned_facility in self.assigned.keys():
                    flow = self.F[facility_id, assigned_facility]
                    if flow > max_flow:
                        max_flow = flow
                        best_assigned = assigned_facility
                
                if max_flow > 0:
                    lines.append(f"  Facility {facility_id} has high flow ({max_flow:.2f}) with Facility {best_assigned}")
        
        return "\n".join(lines)
    
    def get_total_cost(self) -> float:
        """Calculate total cost of current assignment."""
        total_cost = 0.0
        for facility_i, location_i in self.assigned.items():
            for facility_j, location_j in self.assigned.items():
                if facility_i != facility_j:
                    flow = self.F[facility_i, facility_j]
                    distance = self.D[location_i, location_j]
                    total_cost += flow * distance
        return total_cost
