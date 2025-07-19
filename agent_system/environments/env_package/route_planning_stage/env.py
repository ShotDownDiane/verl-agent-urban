import os.path
import sys
import random
sys.path.append("../")

from tqdm import tqdm
import networkx as nx

import traci
from .env_utils import parse_rou_file, get_edge_info, get_congestion_level, get_autonomous_vehicle_observation, update_route, get_env_change_text
from .read_utils import load_json, dump_json
from .urban import decision_making
from .. import utils
import json
import copy
import random

root_dir = utils.get_root_dir()

class Simulation:
    def __init__(self, location, sumo_config_file, route_file, road_info_file, adjacency_file, step_size=1.0, max_steps=1000, worker_port=10000):
        """
        Initialize the simulation.
        :param sumo_config_file: Path to the SUMO configuration file.
        :param route_file: Path to the route file.
        :param step_size: Simulation step size in seconds.
        :param max_steps: Maximum number of simulation steps.
        """
        self.location = location
        self.sumo_config_file = sumo_config_file
        self.route_file = route_file
        self.road_info_file = road_info_file
        self.adjacency_file = adjacency_file
        self.step_size = step_size
        self.max_steps = max_steps
        self.autonomous_vehicles = set()
        self.edges = None
        self.road_info = None
        self.road_network = None
        self.vehicle_start_times = {}
        self.vehicle_end_times = {}
        self.average_travel_time = 0
        self.total_vehicles = 0
        self.completed_vehicles = 0
        self.history = []
        self.worker_port = worker_port
        self.traci_label = None
        self.traci_conn = None
        if not os.path.exists(f"{root_dir}/agent_system/environments/env_package/route_planning/History"):
            os.mkdir(f"{root_dir}/agent_system/environments/env_package/route_planning/History")

    def initialize(self):
        """
        Start the SUMO simulation and select autonomous vehicles.
        """
        sumo_cmd = ["sumo", "-c", self.sumo_config_file, "--no-warnings", "--ignore-route-errors"]
        self.traci_label = f"traci_{self.worker_port}"
        if self.traci_conn is not None:
            try:
                self.traci_conn.close()
            except Exception as e:
                pass

        traci.start(sumo_cmd, label=self.traci_label)
        self.traci_conn = traci.getConnection(self.traci_label)

        # Parse route file and select autonomous vehicles
        all_vehicles = parse_rou_file(self.route_file)
        all_vehicle_ids = [veh_id for veh_id, _, _ in all_vehicles]
        self.total_vehicles = len(all_vehicles)
        self.autonomous_vehicles = set(random.sample(all_vehicle_ids[:200], 50))
        print(f"Selected {len(self.autonomous_vehicles)} vehicles as autonomous vehicles.")

        # Initialize edge information
        self.edges = self.traci_conn.edge.getIDList()
        self.road_info = load_json(self.road_info_file)
        adjacency_matrix = load_json(self.adjacency_file)
        self.road_network = nx.DiGraph()
        for edge in adjacency_matrix:
            road_len = self.road_info[edge]['road_len']
            for neighbor_edge in adjacency_matrix[edge]:
                self.road_network.add_edge(edge, neighbor_edge, weight=road_len)


class RoutePlanningEnv:
    def __init__(self, location, sumo_config_file, route_file, road_info_file, adjacency_file, step_size=180.0, max_steps=43200, reward_scale=1000, worker_port=10000, max_action_steps=100):
        """
        Initialize the Route Planning Environment.
        :param location: Location of the simulation.
        :param sumo_config_file: Path to the SUMO configuration file.
        :param route_file: Path to the route file.
        :param road_info_file: Path to the road information file.
        :param adjacency_file: Path to the adjacency file.
        :param step_size: Simulation step size in seconds.
        :param max_steps: Maximum number of simulation steps.
        """
        self.simulation = Simulation(location, sumo_config_file, route_file, road_info_file, adjacency_file,
                                     step_size, max_steps, worker_port)
        self.reward_scale = reward_scale
        self.max_steps = max_action_steps

        # stage setting
        self.step_index = 0
        self.stage_step = 0
        self.stage_size = 5
        self.step_size_per_stage = 12
        self.trajectory_history = []
        self.reflection_history = []
        self.stage_plans = []
        self.final_score = None
        self.reward_wights = {
            "arrived_vehicles": 1.0,
            "average_traveling_time": 1.0,
        }
        self.weight_manager = utils.WeightManager(list(self.reward_wights.values()))
        weight_values = self.weight_manager.get_weights()
        self.reward_wights = {
            "arrived_vehicles": weight_values[0],
            "average_traveling_time": weight_values[1],
        }
        self.reward_scales = {
            "arrived_vehicles": 50,
            "average_travel_time": 500,
            "average_traveling_time": 500,
        }

        with open(f"{root_dir}/agent_system/environments/env_package/route_planning_stage/Data/initial_plans.json", "r") as f:
            self.init_plans = json.load(f)
        

    def check_valid_reset(self, vehicle_ids, autonomous_vehicles):
        """
        Check if the autonomous vehicles are valid.
        :param vehicle_ids: List of all vehicle IDs in the simulation.
        :param autonomous_vehicles: Set of autonomous vehicle IDs.
        :return: True if all autonomous vehicles are valid, False otherwise.
        """
        for veh_id in vehicle_ids:
            if veh_id in autonomous_vehicles:
                print(f"reset {veh_id}")
                return False
        return True
    
    def check_valid_step(self, vehicle_ids, autonomous_vehicles):
        """
        Check if the autonomous vehicles are valid.
        :param vehicle_ids: List of all vehicle IDs in the simulation.
        :param autonomous_vehicles: Set of autonomous vehicle IDs.
        :return: True if all autonomous vehicles are valid, False otherwise.
        """
        for veh_id in vehicle_ids:
            if veh_id in autonomous_vehicles:
                print(f"step {veh_id}")
                obs_features = self.get_observation()
                if len(obs_features[0]) > self.decision_order:
                    return False
        return True

    def reset(self,seed=None):
        """
        Reset the environment for a new simulation run.
        """
        if self.step_index > 0: # 表示不是第一次，需要更新weight
            performance = [self.final_score["arrived_vehicles"],self.final_score["average_traveling_time"]]
            wights_values = self.weight_manager.update(performance)
            self.reward_wights = {
                "arrived_vehicles": wights_values[0],
                "average_traveling_time": wights_values[1],
            }
        # Reset the stage environmen
        self.step_index = 0
        self.stage_step = 0
        self.stage_size = 5
        self.step_size_per_stage = 12
        self.trajectory_history = []
        self.reflection_history = []
        self.stage_plans = []
        self.final_score = None
        self.fault_times = 0
        self.stage_evaluation_infos = []

        self.autonomous_vehicles = set()
        self.edges = None
        self.road_info = None
        self.road_network = None
        self.vehicle_start_times = {}
        self.vehicle_end_times = {}
        self.average_travel_time = 0
        self.total_vehicles = 0
        self.completed_vehicles = 0
        self.history = []
        self.step_process = self.simulation.step_size

        self.simulation.initialize()

        self.traci_conn = traci.getConnection(self.simulation.traci_label)
        
        self.autonomous_vehicles = self.simulation.autonomous_vehicles
        self.edges = self.simulation.edges
        self.road_info = self.simulation.road_info
        self.road_network = self.simulation.road_network
        while self.check_valid_reset(self.traci_conn.vehicle.getIDList(), self.simulation.autonomous_vehicles) and self.step_process < self.simulation.max_steps:
            self.traci_conn.simulationStep(self.step_process)
            self.step_process += self.simulation.step_size

        self.update_state()
        flag_update = False  
        
        while self.check_valid_step(self.traci_conn.vehicle.getIDList(), self.simulation.autonomous_vehicles) and self.step_process < self.simulation.max_steps:
            self.traci_conn.simulationStep(self.step_process)
            self.step_process += self.simulation.step_size
            flag_update = True
        
        if flag_update:
            print("Vehicles found after continuing simulation.")
            self.update_state()
    
        text_obs = self._current_state["data_texts"][self.decision_order]
        goal_edge = self._current_state["edge_info"][self.decision_order]
        group_state = f"You are controling the {self.decision_order+1}th autonomous vehicle, and total vehicle number is {self.vehicle_size}. The goal of vehicle  {self.decision_order+1} is {goal_edge}\n"
        text_obs = group_state + text_obs
        self.init_plan = random.choice(self.init_plans)
        return text_obs, {"available_actions": self._current_state["candidate_roads"][self.decision_order].split("/"), "stage_plan": self.init_plan, "k": self.stage_step}
    
    def update_state(self):

        self.edges = self.simulation.edges
        for e in self.edges:
            _, vehicle_num, vehicle_speed, vehicle_length, _ = get_edge_info(e)
            occupancy_rate = vehicle_num / (self.road_info[e]["road_len"] / 8.0)
            alpha = occupancy_rate * 0.08 + 0.02
            min_eta = self.road_info[e]["road_len"] / self.road_info[e]["speed_limit"]
            eta = min_eta * (1 + alpha * vehicle_num)

            self.road_info[e].update({
                "vehicle_num": vehicle_num,
                "vehicle_speed": vehicle_speed,
                "vehicle_length": vehicle_length,
                "congestion_level": get_congestion_level(occupancy_rate),
                "min_eta": min_eta,
                "eta": eta
            })
        vehicle_ids = self.traci_conn.vehicle.getIDList()
        current_time = self.traci_conn.simulation.getTime()
        
        for veh_id in vehicle_ids:
            if veh_id not in self.vehicle_start_times and veh_id in self.autonomous_vehicles:
                self.vehicle_start_times[veh_id] = current_time

        obs_features = self.get_observation()
        for i,candidate_roads in enumerate(obs_features[2]):
            obs_features[2][i] = candidate_roads.replace("\"", "")

        self._current_state = {
            "vehicle_ids": obs_features[0],
            "data_texts": obs_features[1],
            "candidate_roads": obs_features[2],
            "routes": obs_features[3],
            "edge_info": obs_features[4],
            "congestion_levels": obs_features[5],
            "vehicle_size": len(obs_features[0]),
            "time": current_time
        }

        self.vehicle_size = self._current_state["vehicle_size"]
        self.decision_order = 0
        self.decisions= []
        self.step_process += self.simulation.step_size
    
    def _parse_action(self, action, option_pools):
        """
        Parse the action and check if it is valid.
        :param action: The action to be parsed.
        :param option_pools: The list of available actions.
        :return: The parsed action or None if invalid.
        """
        if isinstance(action, str):
            for pool in option_pools:
                if pool in action:
                    return pool
        elif isinstance(action, int):
            action = str(action)
            for pool in option_pools:
                if pool in action:
                    return pool
        else:
            print(f"Invalid action type: {type(action)}. Expected str or int.")
            return random.choice(option_pools)

    
    def step(self, action):
        """
        Step function to take an action in the environment.
        Converts LLM action to environment action and steps the base environment.
        """
        # 如果是reflection阶段，直接返回反思结果
        self.step_index+=1
        if (self.step_index % self.step_size_per_stage) == (self.step_size_per_stage - 2):
            obs, reward, terminated, truncated, info = self.reflection_step(action)
        # 如果是planning阶段，直接返回规划结果
        elif self.step_index % self.step_size_per_stage == (self.step_size_per_stage - 1) and self.step_index != 0:
            obs, reward, terminated, truncated, info = self.planning_step(action)
        elif self.step_index % self.step_size_per_stage == 0 and self.step_index != 0:
            print(f"planning:{action}")
            self.stage_plans.append(action)
            self.stage_step += 1
            reward = self.stage_reward_function(self.stage_evaluation_infos[-1]) if self.stage_evaluation_infos else 0
            self._temp_action_infos[4]["stage_plan"] = action
            self._temp_action_infos[4]["k"] = self.stage_step
            obs, reward, terminated, truncated, info = self._temp_action_infos[0], reward, self._temp_action_infos[2], self._temp_action_infos[3], self._temp_action_infos[4] 
        else:
            obs, reward, terminated, truncated, info = self.action_step(action)
            info["stage_plan"] = self.stage_plans[-1] if self.stage_plans else self.init_plan
            info["k"] = self.stage_step
        
        if terminated or truncated or (self.step_index >= self.max_steps):
            # 进行最终评估
            evaluation_info = self.stage_evaluation()
            self.final_score = evaluation_info
            reward += self.stage_reward_function(self.stage_evaluation_infos[-1]) if self.stage_evaluation_infos else 0
            # 记录最终的评估信息
            info["evaluation_info"] = evaluation_info
            for key, value in self.reward_wights.items():
                info["weight_"+key] = value
        
        return obs, reward, terminated, truncated, info
    
    def get_reflection_obs(self) -> str:
        """
        Implements s_ref^{(k)} = Reflection(s_ref^{<k}, tau^{(k)}, R_stage^{(k)})
        """
        # Gather history
        
        Tk = self.stage_step * self.step_size_per_stage
        Tk_plus_1 = (self.stage_step + 1) * self.step_size_per_stage
        past_reflections = self.reflection_history[:self.stage_step]  # s_ref^{<k}
        print(f"Tk: {Tk}, Tk_plus_1: {Tk_plus_1}")
        print(self.trajectory_history)
        print("*" * 20)
        stage_trajectory = self.trajectory_history[Tk:Tk_plus_1]      # τ^{(k)}
        evaluation_info = self.stage_evaluation()
        previous_evaluation = self.stage_evaluation_infos[-1] if self.stage_evaluation_infos else {"arrived_vehicles": "none", "average_traveling_time":"none"}  # R_stage^{(k)}
        changes= {
            "arrived_vehicles": previous_evaluation["arrived_vehicles"] + " -> " + str(evaluation_info["arrived_vehicles"]),
            "average_traveling_time": previous_evaluation["average_traveling_time"] + " -> " + str(evaluation_info["average_traveling_time"]),
        }

        evaluation_summary = ", ".join(
            f"{key}: {value:.3f}" for key, value in evaluation_info.items()
        )
        # 记录变化
        evaluation_summary += "\nChanges: " + ", ".join(
            f"{key}: {changes[key]}" for key in changes
        )

        self.stage_evaluation_infos.append(evaluation_info)

        # Format natural language input

        reflection_prompt = (
            f"Stage {self.stage_step} has ended.\n"
            f"Stage evaluation summary: {evaluation_summary}\n"
        )
        if past_reflections:
            reflection_prompt += "Previous reflections:\n" + "\n".join(past_reflections)

        return reflection_prompt

    def get_stage_plan_obs(self) -> str:
        """
        Implements g^{(k+1)} = Plan(g^{(1)}, s_ref^{(<=k)}, R_stage^{(k)})
        """
        g_1 = self.init_plan                       # g^{(1)}
        reflection_history = self.reflection_history
        previous_reward = self.stage_evaluation_infos[-1] if self.stage_evaluation_infos else {"connect": 0, "travel_cost": 0, "road_cost": 0}  # R_stage^{(k)}
        evaluation_summary = ", ".join(
            f"{key}: {value:.3f}" for key, value in previous_reward.items()
        )
        # Format natural language input
        planning_prompt = (
            f"You are now entering stage {self.stage_step+1}.\n"
            f"Previous reflections:\n" + "\n".join(reflection_history) + "\n"
            f"Last stage reward summary: {evaluation_summary}\n"
        )
        return planning_prompt
    
    def stage_reward_function(self, evaluation_info):
        reward = 0 # 要全部变成+
        reward += evaluation_info["arrived_vehicles"] * self.reward_wights["arrived_vehicles"]
        reward += evaluation_info["average_traveling_time"] * self.reward_wights["average_traveling_time"]
        return reward

    def reflection_step(self, llm_action):
        self.trajectory_history.append(llm_action)
        self._temp_action_infos=self.action_step(llm_action) # 暂时存起来，等reflection阶段结束后再返回
        previous_reward = self.stage_evaluation_infos[-1] if self.stage_evaluation_infos else {"connect": 0, "travel_cost": 0, "road_cost": 0}  # R_stage^{(k)}
        return self.get_reflection_obs(), self._temp_action_infos[1], False, False, {"is_reflex": True, "initial_plan": self.init_plan, "k": self.stage_step, "benefit_info": previous_reward}
    
    def planning_step(self, llm_action):
        print(f"reflextion:{llm_action}")
        self.reflection_history.append(llm_action)
        previous_plans_text = "No previous plan" if len(self.stage_plans) == 0 else ",".join(self.stage_plans)
        previous_reward = self.stage_evaluation_infos[-1] if self.stage_evaluation_infos else {"connect": 0, "travel_cost": 0, "road_cost": 0}  # R_stage^{(k)}
        return self.get_stage_plan_obs(), 0, False, False, {"is_plan": True, "initial_plan": self.init_plan, "previous_plans": previous_plans_text,"k": self.stage_step, "benefit_info": previous_reward}

    def action_step(self, action) -> dict:
        """Take a step in the environment."""
        # env step
        # parse action
        self.trajectory_history.append(action)
        action = self._parse_action(action, self._current_state["candidate_roads"][self.decision_order].split("/"))
        if self.decision_order == self.vehicle_size-1:
            self.decisions.append(action)
            for i, decision in enumerate(self.decisions):
                candidate_roads = self._current_state["candidate_roads"][i].split("/")
                next_road = decision if decision in candidate_roads else None
                if next_road:
                    route = update_route(self._current_state["routes"][i], next_road, self._current_state["edge_info"][i])
                    self.traci_conn.vehicle.setRoute(vehID=self._current_state["vehicle_ids"][i], edgeList=[edge for edge in route])
                else:
                    print(f"Invalid action for vehicle {self._current_state['vehicle_ids'][i]}: {decision}. No route updated.")

            # Check for vehicles that have arrived
            arrived_vehicles = self.traci_conn.simulation.getArrivedIDList()
            current_time = self.traci_conn.simulation.getTime()
            for veh_id in arrived_vehicles:
                if veh_id in self.vehicle_start_times and veh_id not in self.vehicle_end_times:
                    self.vehicle_end_times[veh_id] = current_time
                    self.completed_vehicles += 1

            # Update simulation
            self.traci_conn.simulationStep(self.step_process)
            self.update_state()
            flag = False
            while self.check_valid_step(self.traci_conn.vehicle.getIDList(), self.simulation.autonomous_vehicles) and self.step_process < self.simulation.max_steps:
                # 如果更新之后没有车辆，则继续模拟
                if not flag:
                    print("No vehicles in the simulation, continuing simulation...")
                    flag = True
                self.traci_conn.simulationStep(self.step_process)
                self.step_process += self.simulation.step_size

            if flag:
                print("Vehicles found after continuing simulation.")
                self.update_state()
            try:
                text_obs = self._current_state["data_texts"][self.decision_order]
                goal_edge = self._current_state["edge_info"][self.decision_order]
                group_state = f"You are controlling the {self.decision_order + 1}th vehicle out of {self.vehicle_size} autonomous vehicles. The goal of vehicle  {self.decision_order+1} is {goal_edge}\n"
                text_obs = group_state + text_obs
            except Exception:
                import pdb
                pdb.set_trace()
            # 计算reward
            reward = self.reward_function()
        else:
            self.decisions.append(action)
            self.decision_order += 1
            text_obs = self._current_state["data_texts"][self.decision_order]
            goal_edge = self._current_state["edge_info"][self.decision_order]
            group_state = f"You are controling the {self.decision_order+1}th autonomous vehicle, and total vehicle number is {self.vehicle_size}. The goal of vehicle  {self.decision_order+1} is {goal_edge}\n Before making a decision, you can see the history of your decisions(current road->next road):\n"
            history_action = "\n".join([f"- {i+1}th vehicle: {self._current_state['routes'][i]}->{decision}" for i, decision in enumerate(self.decisions)])
            group_state += history_action + "\n"
            text_obs = group_state + text_obs
            reward = 0

        done = self.step_process >= self.simulation.max_steps

        total_travel_time = sum(
            self.vehicle_end_times[veh_id] - self.vehicle_start_times.get(veh_id, 0)
            for veh_id in self.vehicle_end_times
        )
        self.average_travel_time = total_travel_time / len(self.vehicle_end_times) if self.vehicle_end_times else 0
        
        info = {
            "reward" : reward,
            "obs": text_obs,
            "decision_order": self.decision_order,
            "vehicle_size": self.vehicle_size,
            "average_travel_time": self.average_travel_time,
            "arrived_vehicles": self.completed_vehicles,
            "available_actions": self._current_state["candidate_roads"][self.decision_order].split("/"),
        }  
        
        return text_obs, reward, done, False, info
        
    def reward_function(self):

        total_end_travel_time = sum(
            self.vehicle_end_times[veh_id] - self.vehicle_start_times.get(veh_id, 0)
            for veh_id in self.vehicle_end_times
        )

        average_travel_time = total_end_travel_time / len(self.vehicle_end_times) if self.vehicle_end_times else 0

        traveling_time = sum(
            self._current_state["time"] - self.vehicle_start_times.get(veh_id, 0) if veh_id not in self.vehicle_end_times else self.vehicle_end_times[veh_id] - self.vehicle_start_times.get(veh_id, 0)
            for veh_id in self._current_state["vehicle_ids"]
        )

        num_traveling = len(self.vehicle_start_times) - len(self.vehicle_end_times)
        average_traveling_time = traveling_time / num_traveling if num_traveling > 0 else 0     

        total_travel_time = average_travel_time + average_traveling_time

        reward = -total_travel_time/self.reward_scale  # Negative reward for longer travel times

        return reward
    
    def stage_evaluation(self):

        arrived_vehicles = len(self.vehicle_end_times) 
        
        total_end_travel_time = sum(
            self.vehicle_end_times[veh_id] - self.vehicle_start_times.get(veh_id, 0)
            for veh_id in self.vehicle_end_times
        )

        average_travel_time = total_end_travel_time / len(self.vehicle_end_times) if self.vehicle_end_times else 0

        traveling_time = sum(
            self._current_state["time"] - self.vehicle_start_times.get(veh_id, 0) if veh_id not in self.vehicle_end_times else self.vehicle_end_times[veh_id] - self.vehicle_start_times.get(veh_id, 0)
            for veh_id in self._current_state["vehicle_ids"]
        )


        num_traveling = len(self.vehicle_start_times) - len(self.vehicle_end_times)
        average_traveling_time = traveling_time / num_traveling if num_traveling > 0 else 0     

        evaluation_info = {
            "arrived_vehicles": round(arrived_vehicles / self.reward_scales["arrived_vehicles"], 2),
            "average_traveling_time": round(- average_traveling_time / self.reward_scales["average_traveling_time"],3),
        }

        return evaluation_info


    def get_observation(self):
        """
        Get the current observation of the environment.
        :return: Current observation.
        """
        vehicle_ids = self.traci_conn.vehicle.getIDList()
        return get_autonomous_vehicle_observation(vehicle_ids, self.simulation.autonomous_vehicles,self.simulation.road_info, self.simulation.road_network)


    def close(self):
        """
        Close the environment.
        """
        self.traci_conn.close()
        print("Environment closed.")

    def render(self, mode='human'):
        """
        Render the environment.
        :param mode: Rendering mode.
        """
        if mode == 'human':
            print("Rendering environment...")
            # Implement rendering logic here if needed
        else:
            raise NotImplementedError(f"Render mode '{mode}' is not implemented.")

import os
import ray
@ray.remote(num_cpus=0.25)
class RouteWorker:
    def __init__(self, seed, env_kwargs, worker_port=10000):
        np.random.seed(seed)
        env_kwargs["worker_port"] = worker_port
        self.env = RoutePlanningEnv(**env_kwargs)

    def reset(self, idx=None):
        obs, info = self.env.reset(seed=idx)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward, terminated, truncated, info

    def render(self, mode="human"):
        return self.env.render()

    def close(self):
        try:
            self.env.close()
        except:
            pass


from gymnasium import Env
import numpy as np
import copy
import socket
def is_port_available(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("localhost", port))
            return True
        except OSError:
            return False

class RouteMultiProcEnv(Env):
    def __init__(self, seed=0, env_num=1, group_n=1, env_kwargs=None):
        super().__init__()
        if not ray.is_initialized():
            ray.init(ignore_reinit_error=True)
        self.env_kwargs = env_kwargs or {}
        self.env_num = env_num
        self.group_n = group_n
        self.num_workers = env_num * group_n
        worker_ports = []
        port = 10000 + seed
        while len(worker_ports) < self.num_workers:
            if is_port_available(port):
                worker_ports.append(port)
            port += 1
        print(f"Using worker ports: {worker_ports}")
        self.workers = [
            RouteWorker.remote(seed + i//group_n, copy.deepcopy(self.env_kwargs), worker_port=worker_ports[i])
            for i in range(self.num_workers)
        ]
        self._rng = np.random.RandomState(seed)

    def reset(self):
        idxs = self._rng.randint(0, 10000, size=self.num_workers)
        futures = [w.reset.remote(i) for w, i in zip(self.workers, idxs)]
        results = ray.get(futures)
        obs_list, info_list = zip(*results)
        return list(obs_list), list(info_list)

    def step(self, actions):
        futures = [w.step.remote(a) for w, a in zip(self.workers, actions)]
        results = ray.get(futures)
        obs, rews, terms, truns, infos = zip(*results)
        return list(obs), list(rews), list(terms), list(truns), list(infos)

    def render(self, mode="human", env_idx=None):
        if env_idx is not None:
            return ray.get(self.workers[env_idx].render.remote(mode))
        return ray.get([w.render.remote(mode) for w in self.workers])

    def close(self):
        for w in self.workers:
            w.close.remote()
            ray.kill(w)

def build_route_envs(
    seed: int = 0,
    env_num: int = 1,
    group_n: int = 1,
    is_train: bool = True,
    env_kwargs: dict = None,
):
    """Mirror *build_sokoban_envs* so higher‑level code can swap seamlessly."""
    location = "Manhattan"
    sumo_config = f"{root_dir}/agent_system/environments/env_package/route_planning/Data/Road_Network/{location}_sumo_config.sumocfg"
    route_file = f"{root_dir}/agent_system/environments/env_package/route_planning/Data/Road_Network/{location}_od_0.01.rou.alt.xml"
    road_info_file = f"{root_dir}/agent_system/environments/env_package/route_planning/Data/Road_Network/{location}_road_info.json"
    adjacency_file = f"{root_dir}/agent_system/environments/env_package/route_planning/Data/Road_Network/{location}_adjacency_info.json"
    task_info_file = f"{root_dir}/agent_system/environments/env_package/route_planning/Data/task_info.json"
    max_action_steps = env_kwargs.get("max_steps", 100)

    env_kwargs = {
        "location": location,
        "sumo_config_file": sumo_config,
        "route_file": route_file,
        "road_info_file": road_info_file,
        "adjacency_file": adjacency_file,
        "step_size": 180,
        "max_steps": 9000,
        "max_action_steps": max_action_steps,
    }
    
    return RouteMultiProcEnv(
        seed=seed,
        env_num=env_num,
        group_n=group_n,
        env_kwargs=env_kwargs,
    )

import re
import json
from typing import List, Tuple

def route_projection(actions: List[str]) -> Tuple[List[str], List[int]]:
    """
    An function to process the actions
    actions: the list of actions to be processeed, it is a list of strings.
    action_pools: the list of action pools, each pool is a list of strings.
    """

    valids = [0] * len(actions)

    for i in range(len(actions)):
        original_str = actions[i]  # keep the original string
        actions[i] = actions[i].lower()

        # Attempt to extract the substring within <action>...</action>
        start_tag = "<action>"
        end_tag = "</action>"
        start_idx = actions[i].find(start_tag)
        end_idx = actions[i].find(end_tag)
        try:
            if start_idx == -1 or end_idx == -1:
                # If we can't find a valid <action>...</action> block, mark as invalid
                actions[i] = actions[i][-30:]  # 0 is invalid action for Sokoban
                continue
            # Extract just the content between the tags
            extracted_action = actions[i][start_idx + len(start_tag):end_idx].strip().lower()
            
            actions[i] = extracted_action
            valids[i] = 1

        except:
            actions[i] = actions[i][-30:]

        # check <think>...</think>
        think_start_idx = original_str.find("<think>")
        think_end_idx = original_str.find("</think>")
        if think_start_idx == -1 or think_end_idx == -1:
            valids[i] = 0

    return actions, valids





