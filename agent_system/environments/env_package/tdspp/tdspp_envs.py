import ray
import gymnasium as gym
from gymnasium import Env
import numpy as np
from typing import Dict, Any, Optional
from tdspp_llm_wrapper import LLMWrapperEnv


@ray.remote(num_cpus=0.25)
class TDSPPWorker:
    """TDSPP环境的Ray远程工作器。"""
    
    def __init__(self, seed: int, env_kwargs: Dict[str, Any]):
        """使用环境参数初始化工作器。"""
        np.random.seed(seed)
        self.env = LLMWrapperEnv(**env_kwargs)
    
    def reset(self, idx: Optional[int] = None):
        """重置环境并返回观察。"""
        obs, info = self.env.reset(seed=idx)
        return obs, info
    
    def step(self, action: str):
        """执行动作并返回环境响应。"""
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward, terminated, truncated, info
    
    def render(self, mode: str = "human"):
        """渲染环境状态。"""
        return self.env.render(mode)
    
    def close(self):
        """关闭环境。"""
        try:
            self.env.close()
        except:
            pass


class TDSPPMultiProcEnv(Env):
    """使用Ray的多进程TDSPP环境。"""
    
    def __init__(self, seed: int = 0, env_num: int = 1, group_n: int = 1, 
                 env_kwargs: Optional[Dict[str, Any]] = None):
        """
        初始化多进程TDSPP环境。
        
        Args:
            seed: 基础随机种子
            env_num: 环境数量
            group_n: 组数量 (用于并行训练)
            env_kwargs: 环境配置参数
        """
        super().__init__()
        
        if not ray.is_initialized():
            ray.init(ignore_reinit_error=True)
        
        self.env_kwargs = env_kwargs or {}
        self.env_num = env_num
        self.group_n = group_n
        self.num_workers = env_num * group_n
        
        # 创建Ray工作器
        self.workers = [
            TDSPPWorker.remote(seed + i // group_n, self.env_kwargs)
            for i in range(self.num_workers)
        ]
        
        self._rng = np.random.RandomState(seed)
        
        # Gymnasium接口
        self.action_space = gym.spaces.Text(max_length=50)
        self.observation_space = gym.spaces.Text(max_length=5000)
    
    def reset(self):
        """重置所有环境。"""
        idxs = self._rng.randint(0, 10000, size=self.num_workers)
        futures = [w.reset.remote(i) for w, i in zip(self.workers, idxs)]
        results = ray.get(futures)
        
        observations = [result[0] for result in results]
        infos = [result[1] for result in results]
        
        return observations, infos
    
    def step(self, actions):
        """在所有环境中执行动作。"""
        futures = [w.step.remote(action) for w, action in zip(self.workers, actions)]
        results = ray.get(futures)
        
        observations = [result[0] for result in results]
        rewards = [result[1] for result in results]
        terminateds = [result[2] for result in results]
        truncateds = [result[3] for result in results]
        infos = [result[4] for result in results]
        
        return observations, rewards, terminateds, truncateds, infos
    
    def render(self, mode: str = "human"):
        """渲染所有环境。"""
        futures = [w.render.remote(mode) for w in self.workers]
        results = ray.get(futures)
        return results
    
    def close(self):
        """关闭所有环境并清理Ray工作器。"""
        for w in self.workers:
            w.close.remote()
            ray.kill(w)


def build_tdspp_envs(seed: int = 0, env_num: int = 1, group_n: int = 1, 
                   env_kwargs: Optional[Dict[str, Any]] = None):
    """
    构建TDSPP环境用于训练。
    
    Args:
        seed: 随机种子
        env_num: 训练环境数量
        group_n: 组数量
        env_kwargs: 环境配置
        
    Returns:
        TDSPPMultiProcEnv: 多进程环境
    """
    return TDSPPMultiProcEnv(
        seed=seed,
        env_num=env_num,
        group_n=group_n,
        env_kwargs=env_kwargs
    )
