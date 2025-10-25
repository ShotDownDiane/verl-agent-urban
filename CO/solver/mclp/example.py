"""MCLP Solver Usage Examples"""

from .solver import MCLPSolver
from .data_loader import create_sample_instance


def example_basic_usage():
    """Basic usage example"""
    demands, costs, coverage_matrix, budget = create_sample_instance(5, 3, 100.0)
    solver = MCLPSolver("SCIP")
    solver.load_problem(demands, costs, coverage_matrix, budget)
    result = solver.solve(time_limit=60)
    solver.print_solution_report()
    return result


def run_all_examples():
    """Run basic usage example"""
    print("=== Basic Usage Example ===")
    example_basic_usage()


if __name__ == "__main__":
    run_all_examples()
