import numpy as np
from typing import Tuple, Optional
import os


def generate_random_qap(n: int, seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate random QAP instance with flow and distance matrices.
    
    Args:
        n: Number of facilities/locations
        seed: Random seed for reproducibility
        
    Returns:
        flow_matrix: n×n symmetric flow matrix
        distance_matrix: n×n symmetric distance matrix
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Generate flow matrix (symmetric, diagonal = 0)
    flow_matrix = np.random.uniform(0, 10, (n, n))
    flow_matrix = (flow_matrix + flow_matrix.T) / 2  # Make symmetric
    np.fill_diagonal(flow_matrix, 0)  # Zero diagonal
    
    # Generate distance matrix (symmetric, diagonal = 0)
    # Option 1: Random distances
    distance_matrix = np.random.uniform(1, 20, (n, n))
    distance_matrix = (distance_matrix + distance_matrix.T) / 2  # Make symmetric
    np.fill_diagonal(distance_matrix, 0)  # Zero diagonal
    
    # Option 2: Euclidean distances (uncomment to use)
    # points = np.random.uniform(0, 100, (n, 2))  # Random 2D points
    # distance_matrix = np.zeros((n, n))
    # for i in range(n):
    #     for j in range(n):
    #         distance_matrix[i, j] = np.linalg.norm(points[i] - points[j])
    
    return flow_matrix, distance_matrix


def generate_structured_qap(n: int, seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate structured QAP instance with clustered facilities and locations.
    
    Args:
        n: Number of facilities/locations
        seed: Random seed for reproducibility
        
    Returns:
        flow_matrix: n×n flow matrix with cluster structure
        distance_matrix: n×n distance matrix with cluster structure
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Create clusters
    n_clusters = max(2, n // 5)
    cluster_size = n // n_clusters
    
    # Generate flow matrix with cluster structure
    flow_matrix = np.zeros((n, n))
    
    for cluster in range(n_clusters):
        start_idx = cluster * cluster_size
        end_idx = min((cluster + 1) * cluster_size, n)
        
        # High flow within cluster
        cluster_flow = np.random.uniform(5, 15, (end_idx - start_idx, end_idx - start_idx))
        cluster_flow = (cluster_flow + cluster_flow.T) / 2
        np.fill_diagonal(cluster_flow, 0)
        
        flow_matrix[start_idx:end_idx, start_idx:end_idx] = cluster_flow
        
        # Lower flow between clusters
        for other_cluster in range(n_clusters):
            if other_cluster != cluster:
                other_start = other_cluster * cluster_size
                other_end = min((other_cluster + 1) * cluster_size, n)
                
                inter_flow = np.random.uniform(0.5, 3, (end_idx - start_idx, other_end - other_start))
                flow_matrix[start_idx:end_idx, other_start:other_end] = inter_flow
    
    # Generate distance matrix with cluster structure
    distance_matrix = np.zeros((n, n))
    
    # Create cluster centers
    cluster_centers = np.random.uniform(0, 100, (n_clusters, 2))
    
    for cluster in range(n_clusters):
        start_idx = cluster * cluster_size
        end_idx = min((cluster + 1) * cluster_size, n)
        
        # Points within cluster (close to center)
        cluster_points = cluster_centers[cluster] + np.random.normal(0, 5, (end_idx - start_idx, 2))
        
        # Calculate distances within cluster
        for i in range(end_idx - start_idx):
            for j in range(end_idx - start_idx):
                if i != j:
                    dist = np.linalg.norm(cluster_points[i] - cluster_points[j])
                    distance_matrix[start_idx + i, start_idx + j] = dist
        
        # Calculate distances to other clusters
        for other_cluster in range(n_clusters):
            if other_cluster != cluster:
                other_start = other_cluster * cluster_size
                other_end = min((other_cluster + 1) * cluster_size, n)
                
                other_points = cluster_centers[other_cluster] + np.random.normal(0, 5, (other_end - other_start, 2))
                
                for i in range(end_idx - start_idx):
                    for j in range(other_end - other_start):
                        dist = np.linalg.norm(cluster_points[i] - other_points[j])
                        distance_matrix[start_idx + i, other_start + j] = dist
    
    return flow_matrix, distance_matrix


def load_qaplib_instance(filename: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load QAP instance from QAPLIB format file.
    
    Args:
        filename: Path to QAPLIB instance file
        
    Returns:
        flow_matrix: Flow matrix
        distance_matrix: Distance matrix
    """
    if not os.path.exists(filename):
        raise FileNotFoundError(f"QAPLIB instance file not found: {filename}")
    
    with open(filename, 'r') as f:
        lines = f.readlines()
    
    # Parse QAPLIB format
    n = int(lines[0].strip())
    
    # Read flow matrix
    flow_matrix = np.zeros((n, n))
    line_idx = 1
    
    for i in range(n):
        row_values = []
        while len(row_values) < n:
            if line_idx >= len(lines):
                break
            values = lines[line_idx].strip().split()
            row_values.extend([int(x) for x in values])
            line_idx += 1
        
        flow_matrix[i, :] = row_values[:n]
    
    # Read distance matrix
    distance_matrix = np.zeros((n, n))
    
    for i in range(n):
        row_values = []
        while len(row_values) < n:
            if line_idx >= len(lines):
                break
            values = lines[line_idx].strip().split()
            row_values.extend([int(x) for x in values])
            line_idx += 1
        
        distance_matrix[i, :] = row_values[:n]
    
    return flow_matrix, distance_matrix


def save_qap_instance(flow_matrix: np.ndarray, distance_matrix: np.ndarray, 
                      filename: str, instance_name: str = "custom"):
    """
    Save QAP instance to file in QAPLIB format.
    
    Args:
        flow_matrix: Flow matrix
        distance_matrix: Distance matrix
        filename: Output filename
        instance_name: Name of the instance
    """
    n = flow_matrix.shape[0]
    
    with open(filename, 'w') as f:
        f.write(f"{n}\n")
        f.write(f"# {instance_name}\n")
        
        # Write flow matrix
        for i in range(n):
            f.write(" ".join(map(str, flow_matrix[i])) + "\n")
        
        # Write distance matrix
        for i in range(n):
            f.write(" ".join(map(str, distance_matrix[i])) + "\n")


if __name__ == "__main__":
    # Generate and save sample instances
    for n in [10, 15, 20]:
        # Random instance
        flow_matrix, distance_matrix = generate_random_qap(n, seed=42)
        save_qap_instance(flow_matrix, distance_matrix, f"random_qap_{n}.dat", f"random_{n}")
        
        # Structured instance
        flow_matrix, distance_matrix = generate_structured_qap(n, seed=42)
        save_qap_instance(flow_matrix, distance_matrix, f"structured_qap_{n}.dat", f"structured_{n}")
        
        print(f"Generated QAP instances for n={n}")
