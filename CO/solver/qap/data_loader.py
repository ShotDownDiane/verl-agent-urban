"""QAP Data Loader - Load QAPLIB format data from local directory"""

import os
import numpy as np
from typing import Tuple, Optional, Union, List
from pathlib import Path


class QAPDataLoader:
    """QAPLIB Data Loader for local datasets"""
    
    def __init__(self, data_dir: str = "CO/data/qap/qapdata"):
        """Initialize data loader with local QAPLIB data directory"""
        self.data_dir = Path(data_dir)
        if not self.data_dir.exists():
            raise FileNotFoundError(f"QAPLIB data directory not found: {self.data_dir}")
        
        print(f"QAPLIB data directory: {self.data_dir.absolute()}")
        
    def load_from_file(self, file_path: Union[str, Path]) -> Tuple[np.ndarray, np.ndarray, str]:
        """Load QAP instance from local file"""
        file_path = Path(file_path)
        problem_name = file_path.stem
        
        with open(file_path, 'r') as f:
            lines = [line.strip() for line in f.readlines() if line.strip()]
        
        return self._parse_qaplib_content(lines, problem_name)
    
    def load_instance(self, problem_name: str) -> Tuple[np.ndarray, np.ndarray, str]:
        """Load QAP instance from local data directory"""
        local_path = self.data_dir / f"{problem_name}.dat"
        
        if not local_path.exists():
            raise FileNotFoundError(f"QAPLIB instance not found: {local_path}")
        
        return self.load_from_file(local_path)
    
    def _parse_qaplib_content(self, lines: list, problem_name: str) -> Tuple[np.ndarray, np.ndarray, str]:
        """Parse QAPLIB format content"""
        if not lines:
            raise ValueError("File content is empty")
        
        n = int(lines[0])
        
        if n <= 0:
            raise ValueError(f"Problem size must be positive: {n}")
        
        expected_lines = 1 + 2 * n
        if len(lines) < expected_lines:
            raise ValueError(f"Insufficient file lines: expected {expected_lines} lines, actual {len(lines)} lines")
        
        flow_matrix = self._parse_matrix(lines[1:n+1], n, "flow matrix")
        distance_matrix = self._parse_matrix(lines[n+1:2*n+1], n, "distance matrix")
        
        return flow_matrix, distance_matrix, problem_name
    
    def _parse_matrix(self, lines: list, n: int, matrix_name: str) -> np.ndarray:
        """Parse matrix data"""
        matrix = np.zeros((n, n), dtype=np.float64)
        
        for i, line in enumerate(lines):
            if i >= n:
                break
                
            values = line.split()
            if len(values) != n:
                raise ValueError(f"{matrix_name} row {i+1} data incomplete: expected {n} values, actual {len(values)}")
            
            matrix[i] = [float(val) for val in values]
        
        return matrix



