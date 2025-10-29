import numpy as np
from typing import Dict, List, Tuple, Optional, Set
from Data.generate_instances import get_travel_time, get_manhattan_distance


class TDSPPEnvironment:
    """
    时变最短路径问题(TDSPP)的核心环境实现。
    """
    
    def __init__(self, grid_size: int = 10, start_node: int = 0, goal_node: int = 99,
                 adjacency_dict: Optional[Dict[int, List[int]]] = None,
                 edge_weights: Optional[Dict[Tuple[int, int], float]] = None,
                 time_periods: Optional[List[Tuple[float, float]]] = None,
                 time_coefficients: Optional[List[float]] = None,
                 max_steps: int = 50, max_time: float = 100.0):
        """
        初始化TDSPP环境。
        
        Args:
            grid_size: 网格大小
            start_node: 起点节点
            goal_node: 终点节点
            adjacency_dict: 邻接表
            edge_weights: 边权重
            time_periods: 时段划分
            time_coefficients: 时段权重系数
            max_steps: 最大步数
            max_time: 最大时间限制
        """
        self.grid_size = grid_size
        self.n_nodes = grid_size * grid_size
        self.start_node = start_node
        self.goal_node = goal_node
        self.max_steps = max_steps
        self.max_time = max_time
        
        # 图结构
        self.adjacency_dict = adjacency_dict or {}
        self.edge_weights = edge_weights or {}
        self.time_periods = time_periods or [(0.0, 8.0), (8.0, 17.0), (17.0, 24.0)]
        self.time_coefficients = time_coefficients or [1.5, 1.0, 1.3]
        
        # 验证输入
        assert 0 <= start_node < self.n_nodes, f"Invalid start_node: {start_node}"
        assert 0 <= goal_node < self.n_nodes, f"Invalid goal_node: {goal_node}"
        assert start_node != goal_node, "Start and goal nodes must be different"
        
        # 状态跟踪
        self.current_node: int = start_node
        self.current_time: float = 0.0
        self.visited_nodes: Set[int] = {start_node}
        self.path_history: List[int] = [start_node]
        self.step_count: int = 0
        self.done: bool = False
        
    def reset(self, seed: Optional[int] = None) -> Tuple[str, Dict]:
        """重置环境到初始状态。"""
        if seed is not None:
            np.random.seed(seed)
            
        self.current_node = self.start_node
        self.current_time = 0.0
        self.visited_nodes = {self.start_node}
        self.path_history = [self.start_node]
        self.step_count = 0
        self.done = False
        
        obs = self._get_state_description()
        info = {
            'available_actions': self._get_available_actions(),
            'current_node': self.current_node,
            'current_time': self.current_time,
            'goal_node': self.goal_node,
            'step_count': self.step_count,
            'total_steps': self.max_steps,
            'path_length': len(self.path_history)
        }
        return obs, info
    
    def step(self, action: str) -> Tuple[str, float, bool, bool, Dict]:
        """
        执行一步动作。
        
        Args:
            action: 动作字符串，格式如 "node_X" 或 "move_to_X"
            
        Returns:
            obs: 下一个观察
            reward: 奖励
            terminated: 是否终止
            truncated: 是否截断
            info: 额外信息
        """
        if self.done:
            return self._get_state_description(), 0.0, True, False, {}
            
        # 解析动作
        target_node = self._parse_action(action)
        
        if target_node is None or target_node not in self._get_neighbors(self.current_node):
            # 无效动作
            reward = -1.0
            terminated = False
            truncated = self.step_count >= self.max_steps
        else:
            # 执行移动
            reward = self._execute_move(target_node)
            terminated = target_node == self.goal_node
            truncated = (self.step_count >= self.max_steps or 
                        self.current_time >= self.max_time)
            
        self.step_count += 1
        self.done = terminated or truncated
        
        obs = self._get_state_description()
        info = {
            'available_actions': self._get_available_actions(),
            'current_node': self.current_node,
            'current_time': self.current_time,
            'goal_node': self.goal_node,
            'step_count': self.step_count,
            'total_steps': self.max_steps,
            'path_length': len(self.path_history),
            'is_action_valid': target_node is not None and target_node in self._get_neighbors(self.current_node),
            'reached_goal': terminated
        }
        
        return obs, reward, terminated, truncated, info
    
    def _parse_action(self, action: str) -> Optional[int]:
        """解析动作字符串获取目标节点。"""
        try:
            action = action.strip().lower()
            
            # 提取<action>标签内容
            start_tag = "<action>"
            end_tag = "</action>"
            start_idx = action.find(start_tag)
            end_idx = action.find(end_tag)
            
            if start_idx != -1 and end_idx != -1:
                action = action[start_idx + len(start_tag):end_idx].strip()
            
            # 支持格式: "node_X", "move_to_X", "X"
            if action.startswith("node_"):
                node_id = self._extract_id(action[5:])
            elif action.startswith("move_to_"):
                node_id = self._extract_id(action[8:])
            else:
                node_id = self._extract_id(action)
            
            return node_id if node_id is not None else None
            
        except:
            return None
    
    def _extract_id(self, text: str) -> Optional[int]:
        """从文本中提取数字ID。"""
        import re
        numbers = re.findall(r'\d+', text)
        if numbers:
            return int(numbers[0])
        return None
    
    def _execute_move(self, target_node: int) -> float:
        """执行移动到目标节点并计算奖励。"""
        # 计算旅行时间
        edge = (self.current_node, target_node)
        travel_time = get_travel_time(
            self.edge_weights, 
            self.time_periods, 
            self.time_coefficients, 
            edge, 
            self.current_time
        )
        
        # 更新状态
        self.current_node = target_node
        self.current_time += travel_time
        self.visited_nodes.add(target_node)
        self.path_history.append(target_node)
        
        # 计算奖励
        reward = 0.0
        
        # 到达目标的大奖励
        if target_node == self.goal_node:
            reward += 100.0 / max(self.current_time, 1.0)  # 鼓励快速到达
        
        # 每步惩罚 (鼓励短路径)
        reward -= 0.1
        
        # 重复访问惩罚
        if len(self.path_history) > len(set(self.path_history)):
            reward -= 0.5
        
        return reward
    
    def _get_neighbors(self, node: int) -> List[int]:
        """获取节点的邻居列表。"""
        return self.adjacency_dict.get(node, [])
    
    def _get_available_actions(self) -> List[str]:
        """获取可用动作列表。"""
        neighbors = self._get_neighbors(self.current_node)
        return [f"node_{neighbor}" for neighbor in neighbors]
    
    def _get_state_description(self) -> str:
        """生成当前状态的文本描述。"""
        lines = []
        
        # 头部信息
        lines.append(f"Step {self.step_count}/{self.max_steps}")
        lines.append(f"Current time: {self.current_time:.2f}")
        lines.append(f"Current position: Node {self.current_node}")
        lines.append(f"Goal position: Node {self.goal_node}")
        
        # 计算到目标的曼哈顿距离
        distance_to_goal = get_manhattan_distance(self.current_node, self.goal_node, self.grid_size)
        lines.append(f"Manhattan distance to goal: {distance_to_goal}")
        lines.append("")
        
        # 当前路径
        if len(self.path_history) > 1:
            lines.append("Current path:")
            path_str = " -> ".join(map(str, self.path_history))
            lines.append(f"  {path_str}")
            lines.append("")
        
        # 可用邻居节点及其预计到达时间
        neighbors = self._get_neighbors(self.current_node)
        if neighbors:
            lines.append("Available moves:")
            for neighbor in neighbors:
                edge = (self.current_node, neighbor)
                travel_time = get_travel_time(
                    self.edge_weights, 
                    self.time_periods, 
                    self.time_coefficients, 
                    edge, 
                    self.current_time
                )
                arrival_time = self.current_time + travel_time
                
                # 检查是否已访问
                visited_mark = " (visited)" if neighbor in self.visited_nodes else ""
                
                # 检查是否为目标
                goal_mark = " (GOAL!)" if neighbor == self.goal_node else ""
                
                lines.append(f"  Node {neighbor}: travel_time={travel_time:.2f}, arrival_time={arrival_time:.2f}{visited_mark}{goal_mark}")
            lines.append("")
        
        # 时间信息
        current_period = self._get_current_time_period()
        lines.append(f"Current time period: {current_period}")
        
        # 关键提示
        if self.current_node != self.goal_node:
            lines.append("")
            lines.append("Key insights:")
            
            # 推荐最佳邻居
            if neighbors:
                best_neighbor = min(neighbors, key=lambda n: get_manhattan_distance(n, self.goal_node, self.grid_size))
                lines.append(f"  Node {best_neighbor} is closest to goal")
            
            # 时间建议
            if self.current_time < 8.0:
                lines.append("  Early morning: high traffic, consider waiting")
            elif self.current_time < 17.0:
                lines.append("  Midday: normal traffic conditions")
            else:
                lines.append("  Evening: moderate traffic")
        
        return "\n".join(lines)
    
    def _get_current_time_period(self) -> str:
        """获取当前时间对应的时段描述。"""
        if self.current_time < 8.0:
            return "Early morning rush (0-8h)"
        elif self.current_time < 17.0:
            return "Midday normal (8-17h)"
        else:
            return "Evening rush (17-24h)"
    
    def get_total_travel_time(self) -> float:
        """获取总旅行时间。"""
        return self.current_time
    
    def get_path_length(self) -> int:
        """获取路径长度。"""
        return len(self.path_history)
    
    def is_goal_reached(self) -> bool:
        """检查是否到达目标。"""
        return self.current_node == self.goal_node
