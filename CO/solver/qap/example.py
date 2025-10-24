"""QAP Solver Usage Examples - QAPLIB Local Dataset Testing"""

import time
from typing import List

from .solver import QAPSolver
from .data_loader import QAPDataLoader


def run_simple_qaplib_benchmark():
    """QAPLIB benchmark example with local datasets"""
    print("=== QAPLIB Local Dataset Benchmark Testing ===")
    loader = QAPDataLoader()
    test_instances = ['chr12a', 'nug12', 'had12', 'rou12']
    results = []
    
    for instance_name in test_instances:
        print(f"Loading and solving {instance_name}...")
        try:
            flow, distance, name = loader.load_instance(instance_name)
            solver = QAPSolver("CBC")
            solver.load_problem(flow, distance)
            
            start_time = time.time()
            result = solver.solve(time_limit=300)
            solve_time = time.time() - start_time
            
            results.append({
                'instance': instance_name,
                'size': flow.shape[0],
                'objective': result['objective_value'],
                'time': solve_time,
                'optimal': result['optimal'],
                'status': result['status']
            })
        except Exception as e:
            print(f"Failed to solve {instance_name}: {e}")
            results.append({
                'instance': instance_name,
                'size': 'N/A',
                'objective': 'N/A',
                'time': 'N/A',
                'optimal': False,
                'status': 'ERROR'
            })
    
    print_benchmark_summary(results)
    return results


def print_benchmark_summary(results: List[dict]) -> None:
    """Print benchmark summary"""
    print(f"\n{'Instance':<10} {'Size':<6} {'Objective':<12} {'Time(s)':<8} {'Status':<10}")
    print("-" * 60)
    for result in results:
        obj_str = f"{result['objective']:.2f}" if result['objective'] != 'N/A' and result['objective'] is not None else 'N/A'
        time_str = f"{result['time']:.2f}" if result['time'] != 'N/A' and result['time'] is not None else 'N/A'
        size_str = str(result['size']) if result['size'] != 'N/A' else 'N/A'
        print(f"{result['instance']:<10} {size_str:<6} {obj_str:<12} {time_str:<8} {result['status']:<10}")


def run_all_examples():
    """Run all QAPLIB benchmark examples"""   
    run_simple_qaplib_benchmark()


if __name__ == "__main__":
    run_all_examples()
