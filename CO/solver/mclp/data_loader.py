"""MCLP Data Loader - Load OR-Library format data and generate test instances"""

import os
import numpy as np
from typing import Tuple, Optional, Union
from pathlib import Path


class MCLPDataLoader:
    """MCLP Data Loader for OR-Library format"""
    
    def __init__(self, data_dir: str = "data/mclp"):
        """Initialize data loader"""
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def load_from_file(self, file_path: Union[str, Path]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Load MCLP instance from local file"""
        file_path = Path(file_path)
        
        with open(file_path, 'r') as f:
            lines = [line.strip() for line in f.readlines() if line.strip()]
        
        return self._parse_mclp_content(lines)
    
    def _parse_mclp_content(self, lines: list) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Parse MCLP format content"""
        if len(lines) < 3:
            raise ValueError("File content insufficient")
        
        # First line: m n (demand points, candidate facilities)
        m, n = map(int, lines[0].split())
        
        # Second line: budget
        budget = float(lines[1])
        
        # Next m lines: demand values
        demands = np.array([float(lines[2 + i]) for i in range(m)])
        
        # Next n lines: facility costs
        costs = np.array([float(lines[2 + m + i]) for i in range(n)])
        
        # Remaining lines: coverage matrix (m x n)
        coverage_matrix = np.zeros((m, n))
        line_idx = 2 + m + n
        
        for i in range(m):
            if line_idx + i >= len(lines):
                break
            row_values = list(map(float, lines[line_idx + i].split()))
            for j in range(min(len(row_values), n)):
                coverage_matrix[i, j] = row_values[j]
        
        return demands, costs, coverage_matrix, budget
    
    def create_sample_instance(self, m: int = 5, n: int = 3, budget: float = 100.0, 
                             seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Create sample MCLP instance for testing"""
        np.random.seed(seed)
        
        # Generate random demands
        demands = np.random.uniform(10, 50, m)
        
        # Generate random facility costs
        costs = np.random.uniform(20, 40, n)
        
        # Generate random coverage matrix (0 or 1)
        coverage_matrix = np.random.randint(0, 2, (m, n))
        
        return demands, costs, coverage_matrix, budget
    

def create_sample_instance(m: int = 5, n: int = 3, budget: float = 100.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Create sample MCLP instance for testing"""
    loader = MCLPDataLoader()
    return loader.create_sample_instance(m, n, budget)

