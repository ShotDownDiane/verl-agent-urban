"""TDSSP Solver - Time-Dependent Shortest Path Problem solver using time-dependent Dijkstra"""

import time
import heapq
import numpy as np
from typing import Tuple, Optional, Dict, Any, List, Union


class TDSSPSolver:
    """Time-Dependent Shortest Path Problem Solver"""
    
    def __init__(self):
        """Initialize TDSSP solver"""
        self.graph = {}  # adjacency list: {node: [(neighbor, time_intervals), ...]}
        self.nodes = set()
        self.edges = {}  # edge data: {(u, v): time_intervals}
        self.solution = None
        self.solve_time = 0.0
        
    def load_problem(self, graph: Dict[int, List[Tuple[int, List[Tuple[float, float, float]]]]]) -> None:
        """
        Load TDSSP problem data
        
        Args:
            graph: adjacency list with time-dependent edge weights
                  format: {node: [(neighbor, [(t_start, t_end, weight), ...]), ...]}
        """
        self.graph = graph
        self.nodes = set(graph.keys())
        for node, neighbors in graph.items():
            for neighbor, time_intervals in neighbors:
                self.nodes.add(neighbor)
                self.edges[(node, neighbor)] = time_intervals
    
    def get_travel_time(self, edge: Tuple[int, int], departure_time: float) -> float:
        """Get travel time for edge at given departure time"""
        if edge not in self.edges:
            return float('inf')
        
        time_intervals = self.edges[edge]
        for t_start, t_end, weight in time_intervals:
            if t_start <= departure_time < t_end:
                return weight
        
        # If no interval matches, use the last interval's weight
        if time_intervals:
            return time_intervals[-1][2]
        
        return float('inf')
    
    def solve(self, source: int, target: int, start_time: float = 0.0) -> Dict[str, Any]:
        """
        Solve single TDSSP query using time-dependent Dijkstra
        
        Args:
            source: source node
            target: target node  
            start_time: departure time from source
            
        Returns:
            Solution result dictionary
        """
        if source not in self.nodes or target not in self.nodes:
            raise ValueError("Source or target node not in graph")
        
        start_time_total = time.time()
        
        # Time-dependent Dijkstra algorithm
        arrival_times = {node: float('inf') for node in self.nodes}
        arrival_times[source] = start_time
        
        predecessors = {}
        visited = set()
        
        # Priority queue: (arrival_time, node)
        pq = [(start_time, source)]
        heapq.heapify(pq)
        
        while pq:
            current_time, current_node = heapq.heappop(pq)
            
            if current_node in visited:
                continue
                
            visited.add(current_node)
            
            if current_node == target:
                break
            
            # Explore neighbors
            if current_node in self.graph:
                for neighbor, _ in self.graph[current_node]:
                    if neighbor in visited:
                        continue
                    
                    # Get travel time for current departure time
                    travel_time = self.get_travel_time((current_node, neighbor), current_time)
                    
                    if travel_time == float('inf'):
                        continue
                    
                    new_arrival_time = current_time + travel_time
                    
                    if new_arrival_time < arrival_times[neighbor]:
                        arrival_times[neighbor] = new_arrival_time
                        predecessors[neighbor] = current_node
                        heapq.heappush(pq, (new_arrival_time, neighbor))
        
        # Reconstruct path
        path = []
        if target in predecessors or target == source:
            current = target
            while current is not None:
                path.append(current)
                current = predecessors.get(current)
            path.reverse()
        
        self.solve_time = time.time() - start_time_total
        
        result = {
            'path': path if path else None,
            'arrival_time': arrival_times[target] if arrival_times[target] != float('inf') else None,
            'total_travel_time': arrival_times[target] - start_time if arrival_times[target] != float('inf') else None,
            'solve_time': self.solve_time,
            'feasible': arrival_times[target] != float('inf')
        }
        
        self.solution = result
        return result
    
    def solve_batch(self, queries: List[Tuple[int, int, float]]) -> List[Dict[str, Any]]:
        """
        Solve multiple TDSSP queries
        
        Args:
            queries: list of (source, target, start_time) tuples
            
        Returns:
            List of solution dictionaries
        """
        results = []
        for source, target, start_time in queries:
            result = self.solve(source, target, start_time)
            results.append(result)
        return results
    
    def verify_solution(self, source: int, target: int, start_time: float) -> bool:
        """Verify solution correctness"""
        if not self.solution or not self.solution['path']:
            return False
        
        path = self.solution['path']
        if path[0] != source or path[-1] != target:
            return False
        
        # Verify path connectivity and time consistency
        current_time = start_time
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            if (u, v) not in self.edges:
                return False
            
            travel_time = self.get_travel_time((u, v), current_time)
            if travel_time == float('inf'):
                return False
            
            current_time += travel_time
        
        return True
    
    def print_solution_report(self, source: int, target: int, start_time: float) -> None:
        """Print solution report"""
        print("\n" + "="*60)
        print("TDSSP Solution Report")
        print("="*60)
        
        print(f"Query: {source} -> {target} (departure: {start_time})")
        print(f"Solve time: {self.solve_time:.3f} seconds")
        
        if self.solution and self.solution['feasible']:
            print(f"Path: {' -> '.join(map(str, self.solution['path']))}")
            print(f"Arrival time: {self.solution['arrival_time']:.2f}")
            print(f"Total travel time: {self.solution['total_travel_time']:.2f}")
            print(f"Solution verification: {'PASSED' if self.verify_solution(source, target, start_time) else 'FAILED'}")
        else:
            print("No feasible path found")
        
        print("="*60)
    
    def get_edge_travel_time_at_time(self, edge: Tuple[int, int], time: float) -> float:
        """Get travel time for specific edge at specific time (for analysis)"""
        return self.get_travel_time(edge, time)
    
    def get_graph_info(self) -> Dict[str, Any]:
        """Get graph information"""
        num_edges = len(self.edges)
        num_nodes = len(self.nodes)
        
        return {
            'num_nodes': num_nodes,
            'num_edges': num_edges,
            'nodes': list(self.nodes),
            'edges': list(self.edges.keys())
        }
