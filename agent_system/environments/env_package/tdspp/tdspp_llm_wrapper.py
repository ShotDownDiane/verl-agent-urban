import numpy as np
from gymnasium import Env, spaces
from typing import Dict, Optional
from tdspp_env import TDSPPEnvironment
from Data.generate_instances import generate_random_tdspp


class LLMWrapperEnv(Env):
    """
    为TDSPP环境提供LLM友好的包装器，提供文本观察。
    """
    
    def __init__(self, grid_size: int = 10, seed: Optional[int] = None, 
                 max_steps: int = 50, max_time: float = 100.0):
        """
        初始化TDSPP环境的LLM包装器。
        
        Args:
            grid_size: 网格大小
            seed: 随机种子，用于实例生成
            max_steps: 每episode最大步数
            max_time: 最大时间限制
        """
        super().__init__()
        
        self.grid_size = grid_size
        self.seed = seed
        self.max_steps = max_steps
        self.max_time = max_time
        
        # 生成TDSPP实例
        instance = generate_random_tdspp(grid_size=grid_size, seed=seed)
        
        # 初始化核心环境
        self.core_env = TDSPPEnvironment(
            grid_size=instance['grid_size'],
            start_node=instance['start_node'],
            goal_node=instance['goal_node'],
            adjacency_dict=instance['adjacency_dict'],
            edge_weights=instance['edge_weights'],
            time_periods=instance['time_periods'],
            time_coefficients=instance['time_coefficients'],
            max_steps=max_steps,
            max_time=max_time
        )
        
        # Gymnasium接口
        self.action_space = spaces.Text(max_length=50)
        self.observation_space = spaces.Text(max_length=5000)
        
        # Episode跟踪
        self.episode_count = 0
        
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None):
        """重置环境并返回初始观察。"""
        if seed is not None:
            self.seed = seed
            
        obs, info = self.core_env.reset(seed=seed)
        self.episode_count += 1
        
        # 添加episode信息
        info['episode'] = self.episode_count
        info['grid_size'] = self.grid_size
        info['start_node'] = self.core_env.start_node
        info['goal_node'] = self.core_env.goal_node
        
        return obs, info
    
    def step(self, action: str):
        """执行动作并返回下一个观察。"""
        obs, reward, terminated, truncated, info = self.core_env.step(action)
        
        # 添加episode信息
        info['episode'] = self.episode_count
        info['grid_size'] = self.grid_size
        info['start_node'] = self.core_env.start_node
        info['goal_node'] = self.core_env.goal_node
        
        return obs, reward, terminated, truncated, info
    
    def render(self, mode: str = "human"):
        """渲染当前状态。"""
        if mode == "human":
            print(self.core_env._get_state_description())
        elif mode == "text":
            return self.core_env._get_state_description()
        else:
            raise ValueError(f"Unsupported render mode: {mode}")
    
    def close(self):
        """关闭环境并清理资源。"""
        pass
    
    def get_available_actions(self) -> list:
        """获取当前状态的可用动作列表。"""
        return self.core_env._get_available_actions()
    
    def get_current_node(self) -> int:
        """获取当前节点。"""
        return self.core_env.current_node
    
    def get_goal_node(self) -> int:
        """获取目标节点。"""
        return self.core_env.goal_node
    
    def get_current_time(self) -> float:
        """获取当前时间。"""
        return self.core_env.current_time
    
    def get_path_history(self) -> list:
        """获取路径历史。"""
        return self.core_env.path_history.copy()
    
    def get_total_travel_time(self) -> float:
        """获取总旅行时间。"""
        return self.core_env.get_total_travel_time()
    
    def get_path_length(self) -> int:
        """获取路径长度。"""
        return self.core_env.get_path_length()
    
    def is_goal_reached(self) -> bool:
        """检查是否到达目标。"""
        return self.core_env.is_goal_reached()
    
    def is_done(self) -> bool:
        """检查episode是否结束。"""
        return self.core_env.done
