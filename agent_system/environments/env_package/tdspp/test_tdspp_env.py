import unittest
import numpy as np
from tdspp_env import TDSPPEnvironment
from tdspp_llm_wrapper import LLMWrapperEnv
from tdspp_projection import tdspp_projection, _is_valid_tdspp_action
from Data.generate_instances import generate_random_tdspp, get_travel_time


class TestTDSPPEnvironment(unittest.TestCase):
    """测试TDSPP核心环境。"""
    
    def setUp(self):
        """设置测试环境。"""
        self.grid_size = 5
        self.instance = generate_random_tdspp(grid_size=self.grid_size, seed=42)
        
        self.env = TDSPPEnvironment(
            grid_size=self.instance['grid_size'],
            start_node=self.instance['start_node'],
            goal_node=self.instance['goal_node'],
            adjacency_dict=self.instance['adjacency_dict'],
            edge_weights=self.instance['edge_weights'],
            time_periods=self.instance['time_periods'],
            time_coefficients=self.instance['time_coefficients'],
            max_steps=20
        )
    
    def test_environment_creation(self):
        """测试环境创建。"""
        self.assertEqual(self.env.grid_size, self.grid_size)
        self.assertEqual(self.env.n_nodes, self.grid_size * self.grid_size)
        self.assertIn(self.env.start_node, range(self.env.n_nodes))
        self.assertIn(self.env.goal_node, range(self.env.n_nodes))
        self.assertNotEqual(self.env.start_node, self.env.goal_node)
    
    def test_reset(self):
        """测试环境重置。"""
        obs, info = self.env.reset(seed=123)
        
        self.assertEqual(self.env.current_node, self.env.start_node)
        self.assertEqual(self.env.current_time, 0.0)
        self.assertEqual(self.env.step_count, 0)
        self.assertFalse(self.env.done)
        self.assertIn(self.env.start_node, self.env.visited_nodes)
        self.assertEqual(self.env.path_history, [self.env.start_node])
        
        self.assertIsInstance(obs, str)
        self.assertIsInstance(info, dict)
        self.assertIn('available_actions', info)
    
    def test_valid_action_execution(self):
        """测试有效动作执行。"""
        obs, info = self.env.reset()
        
        # 获取可用动作
        available_actions = self.env._get_available_actions()
        self.assertGreater(len(available_actions), 0)
        
        # 执行第一个可用动作
        action = available_actions[0]
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        self.assertIsInstance(obs, str)
        self.assertIsInstance(reward, float)
        self.assertIsInstance(terminated, bool)
        self.assertIsInstance(truncated, bool)
        self.assertIsInstance(info, dict)
        
        # 检查状态更新
        self.assertEqual(self.env.step_count, 1)
        self.assertGreater(self.env.current_time, 0.0)
    
    def test_invalid_action_handling(self):
        """测试无效动作处理。"""
        obs, info = self.env.reset()
        
        # 执行无效动作
        invalid_action = "node_999"  # 不存在的节点
        obs, reward, terminated, truncated, info = self.env.step(invalid_action)
        
        self.assertEqual(reward, -1.0)  # 无效动作惩罚
        self.assertFalse(terminated)
        self.assertFalse(info['is_action_valid'])
    
    def test_goal_reaching(self):
        """测试到达目标。"""
        # 创建简单的2x2网格环境
        simple_instance = generate_random_tdspp(grid_size=2, seed=42)
        
        simple_env = TDSPPEnvironment(
            grid_size=2,
            start_node=0,
            goal_node=3,
            adjacency_dict=simple_instance['adjacency_dict'],
            edge_weights=simple_instance['edge_weights'],
            time_periods=simple_instance['time_periods'],
            time_coefficients=simple_instance['time_coefficients'],
            max_steps=10
        )
        
        obs, info = simple_env.reset()
        
        # 尝试到达目标
        action = "node_3"  # 直接移动到目标
        obs, reward, terminated, truncated, info = simple_env.step(action)
        
        if simple_env.current_node == 3:  # 如果成功到达
            self.assertTrue(terminated)
            self.assertTrue(info['reached_goal'])
            self.assertGreater(reward, 0)  # 到达目标应该有正奖励
    
    def test_time_dependent_weights(self):
        """测试时变权重计算。"""
        edge = (0, 1)
        if edge in self.env.edge_weights:
            base_time = self.env.edge_weights[edge]
            
            # 测试不同时段的旅行时间
            morning_time = get_travel_time(
                self.env.edge_weights,
                self.env.time_periods,
                self.env.time_coefficients,
                edge,
                5.0  # 早高峰
            )
            
            midday_time = get_travel_time(
                self.env.edge_weights,
                self.env.time_periods,
                self.env.time_coefficients,
                edge,
                10.0  # 平峰
            )
            
            evening_time = get_travel_time(
                self.env.edge_weights,
                self.env.time_periods,
                self.env.time_coefficients,
                edge,
                20.0  # 晚高峰
            )
            
            # 验证时变权重
            self.assertGreater(morning_time, midday_time)  # 早高峰 > 平峰
            self.assertGreater(evening_time, midday_time)  # 晚高峰 > 平峰
    
    def test_fifo_property(self):
        """测试FIFO性质。"""
        edge = (0, 1)
        if edge in self.env.edge_weights:
            # 早出发的到达时间应该不晚于晚出发的
            early_departure = 5.0
            late_departure = 6.0
            
            early_arrival = early_departure + get_travel_time(
                self.env.edge_weights,
                self.env.time_periods,
                self.env.time_coefficients,
                edge,
                early_departure
            )
            
            late_arrival = late_departure + get_travel_time(
                self.env.edge_weights,
                self.env.time_periods,
                self.env.time_coefficients,
                edge,
                late_departure
            )
            
            # FIFO性质: 早出发不晚到达
            self.assertLessEqual(early_arrival, late_arrival)


class TestLLMWrapperEnv(unittest.TestCase):
    """测试LLM包装器环境。"""
    
    def setUp(self):
        """设置测试环境。"""
        self.env = LLMWrapperEnv(grid_size=5, seed=42, max_steps=20)
    
    def test_wrapper_creation(self):
        """测试包装器创建。"""
        self.assertIsInstance(self.env.core_env, TDSPPEnvironment)
        self.assertEqual(self.env.grid_size, 5)
    
    def test_wrapper_reset(self):
        """测试包装器重置。"""
        obs, info = self.env.reset(seed=123)
        
        self.assertIsInstance(obs, str)
        self.assertIsInstance(info, dict)
        self.assertIn('episode', info)
        self.assertIn('grid_size', info)
        self.assertIn('start_node', info)
        self.assertIn('goal_node', info)
    
    def test_wrapper_step(self):
        """测试包装器步进。"""
        obs, info = self.env.reset()
        
        # 获取可用动作
        available_actions = self.env.get_available_actions()
        if available_actions:
            action = available_actions[0]
            obs, reward, terminated, truncated, info = self.env.step(action)
            
            self.assertIsInstance(obs, str)
            self.assertIsInstance(reward, float)
            self.assertIsInstance(terminated, bool)
            self.assertIsInstance(truncated, bool)
    
    def test_helper_methods(self):
        """测试辅助方法。"""
        obs, info = self.env.reset()
        
        self.assertIsInstance(self.env.get_current_node(), int)
        self.assertIsInstance(self.env.get_goal_node(), int)
        self.assertIsInstance(self.env.get_current_time(), float)
        self.assertIsInstance(self.env.get_path_history(), list)
        self.assertIsInstance(self.env.get_total_travel_time(), float)
        self.assertIsInstance(self.env.get_path_length(), int)
        self.assertIsInstance(self.env.is_goal_reached(), bool)
        self.assertIsInstance(self.env.is_done(), bool)


class TestTDSPPProjection(unittest.TestCase):
    """测试TDSPP动作解析。"""
    
    def test_valid_action_formats(self):
        """测试有效动作格式。"""
        valid_actions = [
            "node_5",
            "move_to_10",
            "15"
        ]
        
        for action in valid_actions:
            self.assertTrue(_is_valid_tdspp_action(action), f"Action '{action}' should be valid")
    
    def test_invalid_action_formats(self):
        """测试无效动作格式。"""
        invalid_actions = [
            "invalid",
            "node_",
            "move_to_",
            "node_abc",
            "move_to_xyz",
            "",
            "node_5_extra"
        ]
        
        for action in invalid_actions:
            self.assertFalse(_is_valid_tdspp_action(action), f"Action '{action}' should be invalid")
    
    def test_projection_function(self):
        """测试投影函数。"""
        actions = [
            "<think>I need to move to node 5</think><action>node_5</action>",
            "<think>Moving to node 10</think><action>move_to_10</action>",
            "<think>Going to 15</think><action>15</action>",
            "invalid action without tags",
            "<action>invalid_format</action>"
        ]
        
        processed_actions, valids = tdspp_projection(actions)
        
        self.assertEqual(len(processed_actions), len(actions))
        self.assertEqual(len(valids), len(actions))
        
        # 前三个应该有有效的reasoning和action标签
        self.assertEqual(valids[0], 1)
        self.assertEqual(valids[1], 1)
        self.assertEqual(valids[2], 1)
        
        # 后两个应该无效
        self.assertEqual(valids[3], 0)
        self.assertEqual(valids[4], 0)
    
    def test_tagged_action_formats(self):
        """测试带标签的动作格式。"""
        # 测试带标签的有效格式
        tagged_valid_actions = [
            "<action>node_3</action>",
            "<action>move_to_7</action>",
            "<action>12</action>"
        ]
        
        for action in tagged_valid_actions:
            # 提取标签内容并验证
            start_idx = action.find("<action>")
            end_idx = action.find("</action>")
            if start_idx != -1 and end_idx != -1:
                content = action[start_idx + 8:end_idx].strip()
                self.assertTrue(_is_valid_tdspp_action(content), f"Tagged action '{action}' content '{content}' should be valid")


class TestInstanceGeneration(unittest.TestCase):
    """测试实例生成。"""
    
    def test_grid_graph_generation(self):
        """测试网格图生成。"""
        from Data.generate_instances import generate_grid_graph
        
        adjacency_dict, edge_weights = generate_grid_graph(grid_size=3, seed=42)
        
        # 检查邻接表
        self.assertEqual(len(adjacency_dict), 9)  # 3x3 = 9个节点
        
        # 检查边权重
        self.assertGreater(len(edge_weights), 0)
        
        # 检查权重范围
        for weight in edge_weights.values():
            self.assertGreaterEqual(weight, 1.0)
            self.assertLessEqual(weight, 5.0)
    
    def test_time_functions_generation(self):
        """测试时间函数生成。"""
        from Data.generate_instances import generate_time_functions
        
        time_periods, time_coefficients = generate_time_functions(n_periods=3, seed=42)
        
        self.assertEqual(len(time_periods), 3)
        self.assertEqual(len(time_coefficients), 3)
        
        # 检查时段连续性
        for i in range(len(time_periods) - 1):
            self.assertEqual(time_periods[i][1], time_periods[i + 1][0])
    
    def test_random_tdspp_generation(self):
        """测试随机TDSPP实例生成。"""
        instance = generate_random_tdspp(grid_size=4, seed=42)
        
        self.assertIn('grid_size', instance)
        self.assertIn('n_nodes', instance)
        self.assertIn('adjacency_dict', instance)
        self.assertIn('edge_weights', instance)
        self.assertIn('time_periods', instance)
        self.assertIn('time_coefficients', instance)
        self.assertIn('start_node', instance)
        self.assertIn('goal_node', instance)
        
        self.assertEqual(instance['grid_size'], 4)
        self.assertEqual(instance['n_nodes'], 16)
        self.assertNotEqual(instance['start_node'], instance['goal_node'])


if __name__ == '__main__':
    unittest.main()
