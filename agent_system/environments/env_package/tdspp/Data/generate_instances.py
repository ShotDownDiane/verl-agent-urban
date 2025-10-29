import numpy as np
from typing import Dict, List, Tuple, Optional


def generate_grid_graph(grid_size: int, seed: Optional[int] = None) -> Tuple[Dict[int, List[int]], Dict[Tuple[int, int], float]]:
    """
    生成网格图的邻接表和边权重。
    
    Args:
        grid_size: 网格大小 (grid_size x grid_size)
        seed: 随机种子
        
    Returns:
        adjacency_dict: 邻接表 {node_id: [neighbor_ids]}
        edge_weights: 边权重 {(node1, node2): base_travel_time}
    """
    if seed is not None:
        np.random.seed(seed)
    
    n_nodes = grid_size * grid_size
    adjacency_dict = {}
    edge_weights = {}
    
    # 4-连通网格 (上下左右)
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    
    for i in range(grid_size):
        for j in range(grid_size):
            node_id = i * grid_size + j
            adjacency_dict[node_id] = []
            
            for di, dj in directions:
                ni, nj = i + di, j + dj
                if 0 <= ni < grid_size and 0 <= nj < grid_size:
                    neighbor_id = ni * grid_size + nj
                    adjacency_dict[node_id].append(neighbor_id)
                    
                    # 为每条边分配基础旅行时间 (1-5)
                    base_time = np.random.uniform(1.0, 5.0)
                    edge_weights[(node_id, neighbor_id)] = base_time
    
    return adjacency_dict, edge_weights


def generate_time_functions(n_periods: int = 3, seed: Optional[int] = None) -> Tuple[List[Tuple[float, float]], List[float]]:
    """
    生成时段划分和权重系数。
    
    Args:
        n_periods: 时段数量
        seed: 随机种子
        
    Returns:
        time_periods: [(start_time, end_time), ...]
        time_coefficients: [coefficient1, coefficient2, ...]
    """
    if seed is not None:
        np.random.seed(seed)
    
    if n_periods == 3:
        # 早高峰、平峰、晚高峰
        time_periods = [(0.0, 8.0), (8.0, 17.0), (17.0, 24.0)]
        time_coefficients = [1.5, 1.0, 1.3]  # 高、正常、高
    else:
        # 均匀划分时段
        time_periods = []
        time_coefficients = []
        period_length = 24.0 / n_periods
        
        for i in range(n_periods):
            start_time = i * period_length
            end_time = (i + 1) * period_length
            time_periods.append((start_time, end_time))
            
            # 随机权重系数 (0.8-1.5)
            coefficient = np.random.uniform(0.8, 1.5)
            time_coefficients.append(coefficient)
    
    return time_periods, time_coefficients


def generate_random_tdspp(grid_size: int = 10, seed: Optional[int] = None) -> Dict:
    """
    生成完整的TDSPP实例。
    
    Args:
        grid_size: 网格大小
        seed: 随机种子
        
    Returns:
        包含图结构、时间函数、起点终点的字典
    """
    if seed is not None:
        np.random.seed(seed)
    
    # 生成图结构
    adjacency_dict, edge_weights = generate_grid_graph(grid_size, seed)
    
    # 生成时间函数
    time_periods, time_coefficients = generate_time_functions(3, seed)
    
    # 随机选择起点和终点
    n_nodes = grid_size * grid_size
    
    # 确保起点和终点有合理距离 (至少5个节点)
    min_distance = 5
    max_attempts = 100
    
    for _ in range(max_attempts):
        start_node = np.random.randint(0, n_nodes)
        goal_node = np.random.randint(0, n_nodes)
        
        if start_node != goal_node:
            # 计算曼哈顿距离
            start_row, start_col = start_node // grid_size, start_node % grid_size
            goal_row, goal_col = goal_node // grid_size, goal_node % grid_size
            distance = abs(start_row - goal_row) + abs(start_col - goal_col)
            
            if distance >= min_distance:
                break
    else:
        # 如果找不到合适的起点终点，使用默认值
        start_node = 0
        goal_node = n_nodes - 1
    
    return {
        'grid_size': grid_size,
        'n_nodes': n_nodes,
        'adjacency_dict': adjacency_dict,
        'edge_weights': edge_weights,
        'time_periods': time_periods,
        'time_coefficients': time_coefficients,
        'start_node': start_node,
        'goal_node': goal_node
    }


def get_travel_time(edge_weights: Dict[Tuple[int, int], float], 
                   time_periods: List[Tuple[float, float]], 
                   time_coefficients: List[float],
                   edge: Tuple[int, int], 
                   departure_time: float) -> float:
    """
    计算时变旅行时间。
    
    Args:
        edge_weights: 边基础权重
        time_periods: 时段划分
        time_coefficients: 时段权重系数
        edge: 边 (from_node, to_node)
        departure_time: 出发时间
        
    Returns:
        实际旅行时间
    """
    if edge not in edge_weights:
        return float('inf')
    
    base_time = edge_weights[edge]
    
    # 找到对应的时段
    for i, (start_time, end_time) in enumerate(time_periods):
        if start_time <= departure_time < end_time:
            return base_time * time_coefficients[i]
    
    # 如果时间超出范围，使用最后一个时段的系数
    return base_time * time_coefficients[-1]


def get_manhattan_distance(node1: int, node2: int, grid_size: int) -> int:
    """计算两个节点之间的曼哈顿距离。"""
    row1, col1 = node1 // grid_size, node1 % grid_size
    row2, col2 = node2 // grid_size, node2 % grid_size
    return abs(row1 - row2) + abs(col1 - col2)


if __name__ == "__main__":
    # 生成并测试实例
    instance = generate_random_tdspp(grid_size=5, seed=42)
    
    print(f"Grid size: {instance['grid_size']}")
    print(f"Start node: {instance['start_node']}")
    print(f"Goal node: {instance['goal_node']}")
    print(f"Time periods: {instance['time_periods']}")
    print(f"Time coefficients: {instance['time_coefficients']}")
    
    # 测试旅行时间计算
    edge = (0, 1)
    if edge in instance['edge_weights']:
        base_time = instance['edge_weights'][edge]
        travel_time_morning = get_travel_time(
            instance['edge_weights'], 
            instance['time_periods'], 
            instance['time_coefficients'], 
            edge, 5.0
        )
        print(f"Edge {edge}: base_time={base_time:.2f}, morning_travel_time={travel_time_morning:.2f}")
