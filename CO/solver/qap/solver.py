"""QAP Solver - Quadratic Assignment Problem solver using OR-Tools"""

import time
import numpy as np
from typing import Tuple, Optional, Dict, Any
from ortools.linear_solver import pywraplp


class QAPSolver:
    """Quadratic Assignment Problem Solver"""
    
    def __init__(self, solver_name: str = "CBC"):
        """Initialize QAP solver"""
        self.solver_name = solver_name
        self.solver = None
        self.n = 0
        self.flow_matrix = None
        self.distance_matrix = None
        self.x = None
        self.y = None
        self.solution = None
        self.objective_value = None
        self.solve_time = 0.0
        self.status = None
        
    def load_problem(self, flow_matrix: np.ndarray, distance_matrix: np.ndarray) -> None:
        """Load QAP problem data"""
        if flow_matrix.shape != distance_matrix.shape:
            raise ValueError("Flow matrix and distance matrix dimensions do not match")
        
        if flow_matrix.shape[0] != flow_matrix.shape[1]:
            raise ValueError("Matrices must be square")
        
        self.n = flow_matrix.shape[0]
        self.flow_matrix = flow_matrix.astype(np.float64)
        self.distance_matrix = distance_matrix.astype(np.float64)
        
    def _create_solver(self) -> None:
        """Create OR-Tools solver instance"""
        self.solver = pywraplp.Solver.CreateSolver(self.solver_name)
        if not self.solver:
            raise RuntimeError(f"Failed to create solver: {self.solver_name}")
        
        # Set solver parameters
        self.solver.SetTimeLimit(300000) 
        
    def _create_variables(self) -> None:
        """Create decision variables"""
        # Main decision variables: x[i][k] = 1 if facility i is assigned to location k
        self.x = {}
        for i in range(self.n):
            for k in range(self.n):
                self.x[i, k] = self.solver.IntVar(0, 1, f'x_{i}_{k}')
        
        # Linearization auxiliary variables: y[i][j][k][l] = x[i][k] * x[j][l]
        # Used to handle quadratic terms F[i][j] * D[k][l] * x[i][k] * x[j][l]
        self.y = {}
        for i in range(self.n):
            for j in range(self.n):
                for k in range(self.n):
                    for l in range(self.n):
                        self.y[i, j, k, l] = self.solver.IntVar(0, 1, f'y_{i}_{j}_{k}_{l}')
    
    def _add_constraints(self) -> None:
        """Add constraints"""
        # Constraint 1: Each facility is assigned to exactly one location
        for i in range(self.n):
            constraint = self.solver.Constraint(1, 1, f'facility_{i}_assignment')
            for k in range(self.n):
                constraint.SetCoefficient(self.x[i, k], 1)
        
        # Constraint 2: Each location receives exactly one facility
        for k in range(self.n):
            constraint = self.solver.Constraint(1, 1, f'location_{k}_assignment')
            for i in range(self.n):
                constraint.SetCoefficient(self.x[i, k], 1)
        
        # Constraint 3: Linearization constraints y[i][j][k][l] = x[i][k] * x[j][l]
        # This is equivalent to the following linear constraints:
        # y[i][j][k][l] <= x[i][k]
        # y[i][j][k][l] <= x[j][l]  
        # y[i][j][k][l] >= x[i][k] + x[j][l] - 1
        for i in range(self.n):
            for j in range(self.n):
                for k in range(self.n):
                    for l in range(self.n):
                        # y[i][j][k][l] <= x[i][k]
                        constraint1 = self.solver.Constraint(-self.solver.infinity(), 0, 
                                                           f'linear1_{i}_{j}_{k}_{l}')
                        constraint1.SetCoefficient(self.y[i, j, k, l], 1)
                        constraint1.SetCoefficient(self.x[i, k], -1)
                        
                        # y[i][j][k][l] <= x[j][l]
                        constraint2 = self.solver.Constraint(-self.solver.infinity(), 0,
                                                           f'linear2_{i}_{j}_{k}_{l}')
                        constraint2.SetCoefficient(self.y[i, j, k, l], 1)
                        constraint2.SetCoefficient(self.x[j, l], -1)
                        
                        # y[i][j][k][l] >= x[i][k] + x[j][l] - 1
                        constraint3 = self.solver.Constraint(-1, self.solver.infinity(),
                                                           f'linear3_{i}_{j}_{k}_{l}')
                        constraint3.SetCoefficient(self.y[i, j, k, l], 1)
                        constraint3.SetCoefficient(self.x[i, k], -1)
                        constraint3.SetCoefficient(self.x[j, l], -1)
    
    def _set_objective(self) -> None:
        """Set objective function"""
        objective = self.solver.Objective()
        objective.SetMinimization()
        
        # Objective: minimize Σ_i Σ_j Σ_k Σ_l (F[i][j] * D[k][l] * y[i][j][k][l])
        for i in range(self.n):
            for j in range(self.n):
                for k in range(self.n):
                    for l in range(self.n):
                        coefficient = self.flow_matrix[i, j] * self.distance_matrix[k, l]
                        objective.SetCoefficient(self.y[i, j, k, l], coefficient)
    
    def solve(self, time_limit: int = 300) -> Dict[str, Any]:
        """
        Solve QAP problem
        
        Args:
            time_limit: Time limit in seconds
            
        Returns:
            Solution result dictionary
        """
        if self.flow_matrix is None or self.distance_matrix is None:
            raise ValueError("Please load problem data first")
        
        start_time = time.time()
        
        self._create_solver()
        self.solver.SetTimeLimit(time_limit * 1000) 
        
        self._create_variables()
        
        self._add_constraints()
        
        self._set_objective()
        
        status = self.solver.Solve()
        
        self.solve_time = time.time() - start_time
        self.status = status
        
        result = self._parse_solution()
        result['solve_time'] = self.solve_time
        result['status'] = self._get_status_string(status)
        result['solver_used'] = self.solver_name
        
        return result
    
    
    def _parse_solution(self) -> Dict[str, Any]:
        """Parse solution results"""
        if self.status == pywraplp.Solver.OPTIMAL or self.status == pywraplp.Solver.FEASIBLE:
            self.objective_value = self.solver.Objective().Value()
            
            self.solution = {}
            for i in range(self.n):
                for k in range(self.n):
                    if self.x[i, k].solution_value() > 0.5:  
                        self.solution[i] = k
                        break
            
            return {
                'objective_value': self.objective_value,
                'solution': self.solution,
                'assignment_matrix': self._get_assignment_matrix(),
                'optimal': self.status == pywraplp.Solver.OPTIMAL
            }
        else:
            return {
                'objective_value': None,
                'solution': None,
                'assignment_matrix': None,
                'optimal': False
            }
    
    def _get_assignment_matrix(self) -> np.ndarray:
        """Get assignment matrix"""
        if self.solution is None:
            return None
        
        assignment_matrix = np.zeros((self.n, self.n), dtype=int)
        for facility, location in self.solution.items():
            assignment_matrix[facility, location] = 1
        
        return assignment_matrix
    
    def _get_status_string(self, status: int) -> str:
        """Get solver status string"""
        status_map = {
            pywraplp.Solver.OPTIMAL: "OPTIMAL",
            pywraplp.Solver.FEASIBLE: "FEASIBLE", 
            pywraplp.Solver.INFEASIBLE: "INFEASIBLE",
            pywraplp.Solver.UNBOUNDED: "UNBOUNDED",
            pywraplp.Solver.ABNORMAL: "ABNORMAL",
            pywraplp.Solver.NOT_SOLVED: "NOT_SOLVED"
        }
        return status_map.get(status, f"UNKNOWN_STATUS_{status}")
    
    def _calculate_objective_value(self) -> float:
        """Manually calculate objective function value for verification"""
        if self.solution is None:
            return float('inf')
        
        total_cost = 0.0
        for i in range(self.n):
            for j in range(self.n):
                k = self.solution[i]
                l = self.solution[j]
                total_cost += self.flow_matrix[i, j] * self.distance_matrix[k, l]
        
        return total_cost

