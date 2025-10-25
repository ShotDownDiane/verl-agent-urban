"""MCLP Solver - Maximum Coverage Location Problem solver using OR-Tools SCIP"""

import time
import numpy as np
from typing import Tuple, Optional, Dict, Any, List
from ortools.linear_solver import pywraplp


class MCLPSolver:
    """Maximum Coverage Location Problem Solver"""
    
    def __init__(self, solver_name: str = "SCIP"):
        """Initialize MCLP solver"""
        self.solver_name = solver_name
        self.solver = None
        self.m = 0  # number of demand points
        self.n = 0  # number of candidate facilities
        self.demands = None
        self.costs = None
        self.coverage_matrix = None
        self.budget = None
        self.y = None  # facility selection variables
        self.z = None  # coverage variables
        self.solution = None
        self.objective_value = None
        self.solve_time = 0.0
        self.status = None
        
    def load_problem(self, demands: np.ndarray, costs: np.ndarray, 
                    coverage_matrix: np.ndarray, budget: float) -> None:
        """Load MCLP problem data"""
        if len(demands) != coverage_matrix.shape[0]:
            raise ValueError("Demands length must match coverage matrix rows")
        
        if len(costs) != coverage_matrix.shape[1]:
            raise ValueError("Costs length must match coverage matrix columns")
        
        if budget <= 0:
            raise ValueError("Budget must be positive")
        
        self.m = len(demands)
        self.n = len(costs)
        self.demands = demands.astype(np.float64)
        self.costs = costs.astype(np.float64)
        self.coverage_matrix = coverage_matrix.astype(np.float64)
        self.budget = float(budget)
        
    def _create_solver(self) -> None:
        """Create OR-Tools solver instance"""
        self.solver = pywraplp.Solver.CreateSolver(self.solver_name)
        if not self.solver:
            raise RuntimeError(f"Failed to create solver: {self.solver_name}")
        
        self.solver.SetTimeLimit(300000)
        
    def _create_variables(self) -> None:
        """Create decision variables"""
        # Facility selection variables: y[j] = 1 if facility j is selected
        self.y = {}
        for j in range(self.n):
            self.y[j] = self.solver.BoolVar(f'y_{j}')
        
        # Coverage variables: z[i] = 1 if demand point i is covered
        self.z = {}
        for i in range(self.m):
            self.z[i] = self.solver.BoolVar(f'z_{i}')
    
    def _add_constraints(self) -> None:
        """Add constraints"""
        # Coverage constraints: z[i] <= sum(y[j] for j in N_i)
        for i in range(self.m):
            constraint = self.solver.Constraint(-self.solver.infinity(), 0, f'coverage_{i}')
            constraint.SetCoefficient(self.z[i], 1)
            for j in range(self.n):
                if self.coverage_matrix[i, j] > 0:
                    constraint.SetCoefficient(self.y[j], -1)
        
        # Budget constraint: sum(c[j] * y[j]) <= budget
        budget_constraint = self.solver.Constraint(-self.solver.infinity(), self.budget, 'budget')
        for j in range(self.n):
            budget_constraint.SetCoefficient(self.y[j], self.costs[j])
    
    def _set_objective(self) -> None:
        """Set objective function"""
        objective = self.solver.Objective()
        objective.SetMaximization()
        
        # Objective: maximize sum(a[i] * z[i])
        for i in range(self.m):
            objective.SetCoefficient(self.z[i], self.demands[i])
    
    def solve(self, time_limit: int = 300) -> Dict[str, Any]:
        """
        Solve MCLP problem
        
        Args:
            time_limit: Time limit in seconds
            
        Returns:
            Solution result dictionary
        """
        if self.demands is None or self.costs is None or self.coverage_matrix is None:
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
            
            selected_facilities = []
            covered_demands = []
            
            for j in range(self.n):
                if self.y[j].solution_value() > 0.5:
                    selected_facilities.append(j)
            
            for i in range(self.m):
                if self.z[i].solution_value() > 0.5:
                    covered_demands.append(i)
            
            self.solution = {
                'selected_facilities': selected_facilities,
                'covered_demands': covered_demands,
                'total_coverage': sum(self.demands[i] for i in covered_demands),
                'total_cost': sum(self.costs[j] for j in selected_facilities)
            }
            
            return {
                'objective_value': self.objective_value,
                'solution': self.solution,
                'optimal': self.status == pywraplp.Solver.OPTIMAL
            }
        else:
            return {
                'objective_value': None,
                'solution': None,
                'optimal': False
            }
    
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
    
    def verify_solution(self) -> bool:
        """Verify solution feasibility"""
        if self.solution is None:
            return False
        
        # Check budget constraint
        total_cost = sum(self.costs[j] for j in self.solution['selected_facilities'])
        if total_cost > self.budget + 1e-6:
            return False
        
        # Check coverage constraints
        for i in self.solution['covered_demands']:
            can_be_covered = any(
                self.coverage_matrix[i, j] > 0 and j in self.solution['selected_facilities']
                for j in range(self.n)
            )
            if not can_be_covered:
                return False
        
        return True
    
    def print_solution_report(self) -> None:
        """Print solution report"""
        print("\n" + "="*60)
        print("MCLP Solution Report")
        print("="*60)
        
        print(f"Problem size: {self.m} demand points, {self.n} candidate facilities")
        print(f"Solver: {self.solver_name}")
        print(f"Solve status: {self._get_status_string(self.status)}")
        print(f"Solve time: {self.solve_time:.3f} seconds")
        print(f"Budget: {self.budget}")
        
        if self.objective_value is not None:
            print(f"Objective value: {self.objective_value:.6f}")
            
            if self.solution is not None:
                print(f"\nSelected facilities: {self.solution['selected_facilities']}")
                print(f"Covered demand points: {self.solution['covered_demands']}")
                print(f"Total coverage: {self.solution['total_coverage']:.2f}")
                print(f"Total cost: {self.solution['total_cost']:.2f}")
                print(f"Budget utilization: {self.solution['total_cost']/self.budget*100:.1f}%")
                
                print(f"\nSolution verification: {'PASSED' if self.verify_solution() else 'FAILED'}")
            else:
                print("No feasible solution found")
        else:
            print("No feasible solution found")
        
        print("="*60)
