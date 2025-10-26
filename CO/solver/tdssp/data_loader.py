"""TDSSP Data Loader - Load graph data and generate test instances"""

import os
import numpy as np
from typing import Tuple, Optional, Union, Dict, List
from pathlib import Path


class TDSSPDataLoader:
    """TDSSP Data Loader for graph formats"""
    
    def __init__(self, data_dir: str = "data/tdssp"):
        """Initialize data loader"""
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def load_from_edge_list(self, file_path: Union[str, Path]) -> Dict[int, List[Tuple[int, List[Tuple[float, float, float]]]]]:
        """Load TDSSP instance from edge list file"""
        file_path = Path(file_path)
        
        with open(file_path, 'r') as f:
            lines = [line.strip() for line in f.readlines() if line.strip()]
        
        return self._parse_edge_list_content(lines)
    
    def _parse_edge_list_content(self, lines: list) -> Dict[int, List[Tuple[int, List[Tuple[float, float, float]]]]]:
        """Parse edge list format content"""
        graph = {}
        
        for line in lines:
            if line.startswith('#') or not line:
                continue
            
            parts = line.split()
            if len(parts) < 3:
                continue
            
            u = int(parts[0])
            v = int(parts[1])
            
            # Parse time intervals: format "t1,t2,weight;t3,t4,weight;..."
            time_intervals = []
            if len(parts) > 2:
                interval_str = parts[2]
                for interval in interval_str.split(';'):
                    if interval:
                        t_start, t_end, weight = map(float, interval.split(','))
                        time_intervals.append((t_start, t_end, weight))
            
            if u not in graph:
                graph[u] = []
            graph[u].append((v, time_intervals))
        
        return graph
    
    def create_sample_instance(self, num_nodes: int = 5, num_edges: int = 8, 
                             time_periods: int = 3, seed: int = 42) -> Dict[int, List[Tuple[int, List[Tuple[float, float, float]]]]]:
        """Create sample TDSSP instance for testing"""
        np.random.seed(seed)
        
        graph = {}
        
        # Ensure all nodes are present in the graph
        for i in range(num_nodes):
            graph[i] = []
        
        # Generate time intervals helper function
        def generate_time_intervals():
            time_intervals = []
            for i in range(time_periods):
                t_start = i * 8.0  # 8-hour periods
                t_end = (i + 1) * 8.0
                weight = np.random.uniform(5, 20)  # Random travel time
                time_intervals.append((t_start, t_end, weight))
            return time_intervals
        
        # First, create a spanning tree to ensure connectivity
        if num_nodes > 1:
            for i in range(num_nodes - 1):
                u = i
                v = i + 1
                time_intervals = generate_time_intervals()
                graph[u].append((v, time_intervals))
        
        # Add remaining random edges
        edges_added = num_nodes - 1  # We already added edges for spanning tree
        max_attempts = num_edges * 3  # Prevent infinite loop
        attempts = 0
        
        while edges_added < num_edges and attempts < max_attempts:
            u = np.random.randint(0, num_nodes)
            v = np.random.randint(0, num_nodes)
            attempts += 1
            
            if u != v and not any(neighbor == v for neighbor, _ in graph[u]):
                time_intervals = generate_time_intervals()
                graph[u].append((v, time_intervals))
                edges_added += 1
        
        return graph
    
    def create_grid_instance(self, rows: int = 3, cols: int = 3, 
                           congestion_factor: float = 2.0, seed: int = 42) -> Dict[int, List[Tuple[int, List[Tuple[float, float, float]]]]]:
        """Create grid network instance (simulating urban road network)"""
        np.random.seed(seed)
        
        graph = {}
        num_nodes = rows * cols
        
        # Create grid connections
        for i in range(rows):
            for j in range(cols):
                node = i * cols + j
                graph[node] = []
                
                # Right neighbor
                if j < cols - 1:
                    right_node = i * cols + (j + 1)
                    time_intervals = self._generate_congestion_intervals(congestion_factor)
                    graph[node].append((right_node, time_intervals))
                
                # Down neighbor
                if i < rows - 1:
                    down_node = (i + 1) * cols + j
                    time_intervals = self._generate_congestion_intervals(congestion_factor)
                    graph[node].append((down_node, time_intervals))
        
        return graph
    
    def _generate_congestion_intervals(self, congestion_factor: float) -> List[Tuple[float, float, float]]:
        """Generate time intervals with congestion patterns"""
        # Morning rush: 7-9, Evening rush: 17-19
        intervals = [
            (0, 7, 10.0),                    # Night: normal speed
            (7, 9, 10.0 * congestion_factor), # Morning rush: congested
            (9, 17, 10.0),                    # Day: normal speed
            (17, 19, 10.0 * congestion_factor), # Evening rush: congested
            (19, 24, 10.0)                    # Evening: normal speed
        ]
        return intervals


def create_sample_instance(num_nodes: int = 5, num_edges: int = 8, 
                         time_periods: int = 3) -> Dict[int, List[Tuple[int, List[Tuple[float, float, float]]]]]:
    """Create sample TDSSP instance for testing"""
    loader = TDSSPDataLoader()
    return loader.create_sample_instance(num_nodes, num_edges, time_periods)


def create_grid_instance(rows: int = 3, cols: int = 3, 
                       congestion_factor: float = 2.0) -> Dict[int, List[Tuple[int, List[Tuple[float, float, float]]]]]:
    """Create grid TDSSP instance for testing"""
    loader = TDSSPDataLoader()
    return loader.create_grid_instance(rows, cols, congestion_factor)
