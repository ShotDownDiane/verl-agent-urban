"""TDSSP Solver Usage Examples"""

from .solver import TDSSPSolver
from .data_loader import create_sample_instance, create_grid_instance


def example_basic_usage():
    """Basic usage example"""
    print("=== Basic TDSSP Usage Example ===")
    
    # Create sample graph
    graph = create_sample_instance(5, 8, 3)
    
    # Initialize solver
    solver = TDSSPSolver()
    solver.load_problem(graph)
    
    # Solve single query
    source, target = 0, 4
    start_time = 10.0
    result = solver.solve(source, target, start_time)
    
    solver.print_solution_report(source, target, start_time)
    return result


def example_batch_queries():
    """Batch queries example"""
    print("\n=== Batch Queries Example ===")
    
    # Create grid network
    graph = create_grid_instance(4, 4, congestion_factor=2.0)
    
    solver = TDSSPSolver()
    solver.load_problem(graph)
    
    # Multiple queries
    queries = [
        (0, 15, 8.0),   # Morning rush hour
        (0, 15, 14.0),  # Afternoon
        (0, 15, 20.0),  # Evening
        (3, 12, 9.0),   # Different source-target
        (5, 10, 18.0)   # Evening rush
    ]
    
    print(f"Solving {len(queries)} queries...")
    results = solver.solve_batch(queries)
    
    print(f"{'Query':<15} {'Path':<20} {'Travel Time':<12} {'Status'}")
    print("-" * 60)
    
    for i, (source, target, start_time) in enumerate(queries):
        result = results[i]
        path_str = " -> ".join(map(str, result['path'])) if result['path'] else "No path"
        travel_time = f"{result['total_travel_time']:.1f}" if result['total_travel_time'] else "N/A"
        status = "✓" if result['feasible'] else "✗"
        print(f"({source}→{target}@{start_time:.0f})<15 {path_str:<20} {travel_time:<12} {status}")
    
    return results


def run_all_examples():
    """Run all examples"""
    example_basic_usage()
    example_batch_queries()

if __name__ == "__main__":
    run_all_examples()
