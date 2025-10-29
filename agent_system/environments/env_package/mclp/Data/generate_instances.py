import numpy as np
from typing import Dict, List, Tuple, Optional


def generate_random_mclp(
    n_demands: int,
    n_facilities: int, 
    budget: float,
    coverage_radius: float,
    seed: Optional[int] = None
) -> Dict:
    """
    Generate random MCLP instance.
    
    Args:
        n_demands: Number of demand points
        n_facilities: Number of facility candidates
        budget: Total budget constraint
        coverage_radius: Coverage radius for facilities
        seed: Random seed for reproducibility
        
    Returns:
        Dictionary containing:
        - demand_points: List of (x, y, demand_value) tuples
        - facility_candidates: List of (x, y, cost) tuples
        - coverage_matrix: Boolean matrix (n_demands × n_facilities)
        - budget: Total budget
        - coverage_radius: Coverage radius
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Generate demand points in [0, 100] × [0, 100] region
    demand_coords = np.random.uniform(0, 100, (n_demands, 2))
    demand_values = np.random.randint(10, 101, n_demands)
    demand_points = [(x, y, demand) for (x, y), demand in zip(demand_coords, demand_values)]
    
    # Generate facility candidates
    facility_coords = np.random.uniform(0, 100, (n_facilities, 2))
    
    # Generate costs ensuring budget can build 3-5 facilities
    avg_cost = budget / 4  # Target 4 facilities on average
    facility_costs = np.random.uniform(avg_cost * 0.5, avg_cost * 1.5, n_facilities)
    facility_candidates = [(x, y, cost) for (x, y), cost in zip(facility_coords, facility_costs)]
    
    # Compute coverage matrix
    coverage_matrix = np.zeros((n_demands, n_facilities), dtype=bool)
    for i, (dx, dy, _) in enumerate(demand_points):
        for j, (fx, fy, _) in enumerate(facility_candidates):
            distance = np.sqrt((dx - fx)**2 + (dy - fy)**2)
            coverage_matrix[i, j] = distance <= coverage_radius
    
    return {
        'demand_points': demand_points,
        'facility_candidates': facility_candidates,
        'coverage_matrix': coverage_matrix,
        'budget': budget,
        'coverage_radius': coverage_radius
    }


def generate_structured_mclp(
    n_demands: int,
    n_facilities: int,
    budget: float,
    coverage_radius: float,
    seed: Optional[int] = None
) -> Dict:
    """
    Generate structured MCLP instance with clustered demand and facilities.
    
    Args:
        n_demands: Number of demand points
        n_facilities: Number of facility candidates
        budget: Total budget constraint
        coverage_radius: Coverage radius for facilities
        seed: Random seed for reproducibility
        
    Returns:
        Dictionary containing MCLP instance data
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Create 3 clusters for demand points
    n_clusters = 3
    cluster_centers = np.array([[20, 20], [50, 80], [80, 30]])
    cluster_sizes = np.random.multinomial(n_demands, [1/3, 1/3, 1/3])
    
    demand_points = []
    for cluster_idx, size in enumerate(cluster_sizes):
        center = cluster_centers[cluster_idx]
        coords = np.random.normal(center, 15, (size, 2))
        coords = np.clip(coords, 0, 100)  # Keep within bounds
        demands = np.random.randint(10, 101, size)
        
        for (x, y), demand in zip(coords, demands):
            demand_points.append((x, y, demand))
    
    # Generate facilities with some strategic placement
    facility_candidates = []
    avg_cost = budget / 4
    
    # Place some facilities near cluster centers
    for center in cluster_centers:
        cost = np.random.uniform(avg_cost * 0.8, avg_cost * 1.2)
        facility_candidates.append((center[0], center[1], cost))
    
    # Add remaining facilities randomly
    remaining = n_facilities - len(cluster_centers)
    if remaining > 0:
        coords = np.random.uniform(0, 100, (remaining, 2))
        costs = np.random.uniform(avg_cost * 0.5, avg_cost * 1.5, remaining)
        for (x, y), cost in zip(coords, costs):
            facility_candidates.append((x, y, cost))
    
    # Compute coverage matrix
    coverage_matrix = np.zeros((n_demands, n_facilities), dtype=bool)
    for i, (dx, dy, _) in enumerate(demand_points):
        for j, (fx, fy, _) in enumerate(facility_candidates):
            distance = np.sqrt((dx - fx)**2 + (dy - fy)**2)
            coverage_matrix[i, j] = distance <= coverage_radius
    
    return {
        'demand_points': demand_points,
        'facility_candidates': facility_candidates,
        'coverage_matrix': coverage_matrix,
        'budget': budget,
        'coverage_radius': coverage_radius
    }


def validate_mclp_instance(instance: Dict) -> bool:
    """
    Validate MCLP instance data.
    
    Args:
        instance: MCLP instance dictionary
        
    Returns:
        True if valid, False otherwise
    """
    try:
        demand_points = instance['demand_points']
        facility_candidates = instance['facility_candidates']
        coverage_matrix = instance['coverage_matrix']
        budget = instance['budget']
        coverage_radius = instance['coverage_radius']
        
        # Check dimensions
        n_demands = len(demand_points)
        n_facilities = len(facility_candidates)
        
        if coverage_matrix.shape != (n_demands, n_facilities):
            return False
        
        # Check data types and ranges
        for x, y, demand in demand_points:
            if not (0 <= x <= 100 and 0 <= y <= 100 and demand > 0):
                return False
        
        for x, y, cost in facility_candidates:
            if not (0 <= x <= 100 and 0 <= y <= 100 and cost > 0):
                return False
        
        if budget <= 0 or coverage_radius <= 0:
            return False
        
        return True
        
    except (KeyError, TypeError, ValueError):
        return False



