from gymnasium import Env, spaces
import numpy as np
from . import evaluation_framework_plus as ef
from .online_env_tensor import StationPlacement
from jinja2 import Template
import json
import random
from .. import utils


class LLMWrapperEnv(Env):
    """
    Wraps the StationPlacement env to produce string/text-based observations and accept discrete LLM-style actions.
    """

    def __init__(self, **env_kwargs):
        super(LLMWrapperEnv, self).__init__()
        self.max_steps = env_kwargs.pop('max_steps', 100)  # Default to 100 if not provided
        self.base_env = StationPlacement(**env_kwargs)
        self.action_space = spaces.Discrete(5)  # A-E mapped to 0-4
        self.observation_space = spaces.Text(5120)  # Dummy placeholder; actual output is string
        self.node_list = self.base_env.node_list
        self.previous_action = None
        self.old_node_benefit_info = None
        self.fault_times = 0
        self.new_node_benefit_info = None
        self.step_index = 0
        self.stage_step = 0
        self.stage_size = 5
        self.step_size_per_stage = 7
        self.trajectory_history = []
        self.reflection_history = []
        self.stage_plans = []
        self.final_score = None
        self.reward_wights = {
            "coverage": 1.0,
            "cost": 0.5
        }
        self.weight_manager = utils.WeightManager(list(self.reward_wights.values()))
        weight_values = self.weight_manager.get_weights()
        self.reward_wights = {
            "coverage": weight_values[0],
            "cost": weight_values[1]
        }
        root_dir = utils.get_root_dir()
        with open(f"{root_dir}/agent_system/environments/env_package/poi_placement_stage/Data/initial_plans.json", "r") as f:
            self.init_plans = json.load(f)

    def reset(self, seed=None, options=None):
        if self.step_index > 0: # 表示不是第一次，需要更新weight
            performance = [self.final_score["cov"], self.final_score["cos"]]
            wights_values = self.weight_manager.update(performance)
            self.reward_wights = {
                "coverage": wights_values[0],
                "cost": wights_values[1]
            }
        obs, _ = self.base_env.reset(seed=int(seed))
        my_benefit, my_cost, charg_time, wait_time, travel_time = ef.existing_score(self.base_env.plan_instance.plan,self.base_env.node_list)
        self.old_node_benefit_info = {
            "cov": my_benefit,
            "cos": my_cost,
            "chg": charg_time,
            "wat": wait_time,
            "tra": travel_time
        }
        self.trajectory_history = []
        self.reflection_history = []
        self.stage_plans = []
        self.stage_step = 0
        self.fault_times = 0
        self.step_index = 0
        self.final_score = None
        self.new_node_benefit_info = None
        self.stage_evaluation_infos = []
        self.init_plan = random.choice(self.init_plans)
        self.stage_plans.append(self.init_plan)
        text_obs = self._generate_llm_observation()
        return text_obs, {"available_actions": ["A", "B", "C", "D", "E"], "benefit_info": self.old_node_benefit_info, "stage_plan": self.init_plan, "k": self.stage_step}

    def convert_llm_action_to_env_action(self, llm_action):
        """
        Converts LLM action to environment action.
        Example llm_action: {"summary": "Install 3 fast chargers at node 1", "answer": "A"}
        Maps "A" to 0, "B" to 1, etc.
        """
        action_map = {
            "A": 0,
            "B": 1,
            "C": 2,
            "D": 3,
            "E": 4
        }
        return action_map.get(llm_action, -1)
    
    def _parse_decision(self, decision: str) -> int:
        """
        Extract the road id from the decision string.

        :param decision: Decision string (e.g., "road_3").
        :return: Parsed road id as integer.
        """
        decision = decision.upper()
        for action in ["A", "B", "C", "D", "E"]:
            if decision.startswith(action):
                return action
        return -1  # Invalid action

    def get_reflection_obs(self) -> str:
        """
        Implements s_ref^{(k)} = Reflection(s_ref^{<k}, tau^{(k)}, R_stage^{(k)})
        """
        # Gather history
        
        Tk = self.stage_step * self.step_size_per_stage
        Tk_plus_1 = (self.stage_step + 1) * self.step_size_per_stage
        past_reflections = self.reflection_history[:self.stage_step]  # s_ref^{<k}
        stage_trajectory = self.trajectory_history[Tk:Tk_plus_1]      # τ^{(k)}
        evaluation_info = self.base_env.stage_evaluation()          # R_stage^{(k)}
        previous_evaluation = self.stage_evaluation_infos[-1] if self.stage_evaluation_infos else {"cov": 0, "cos": 0}
        changes= {
            "coverage": str(previous_evaluation["cov"]) + "->" +  str(evaluation_info["cov"]),
            "cost": str(previous_evaluation["cos"]) + "->" + str(evaluation_info["cos"]),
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
        previous_reward = self.stage_evaluation_infos[-1] if self.stage_evaluation_infos else {"cov": 0, "cos": 0}  # R_stage^{(k)}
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
        reward = 0
        reward += self.reward_wights["coverage"] * evaluation_info["cov"]
        reward -= self.reward_wights["cost"] * evaluation_info["cos"]
        return reward

    def reflection_step(self, llm_action):
        self.trajectory_history.append(llm_action)
        self._temp_action_infos=self.action_step(llm_action) # 暂时存起来，等reflection阶段结束后再返回
        return self.get_reflection_obs(), self._temp_action_infos[1], False, False, {"is_reflex": True, "initial_plan": self.init_plan, "k": self.stage_step, "benefit_info": self.old_node_benefit_info}
    
    def planning_step(self, llm_action):
        print(f"reflextion:{llm_action}")
        self.reflection_history.append(llm_action)
        previous_plans_text = "No previous plan" if len(self.stage_plans) == 0 else ",".join(self.stage_plans)
        return self.get_stage_plan_obs(), 0, False, False, {"is_plan": True, "initial_plan": self.init_plan, "previous_plans": previous_plans_text,"k": self.stage_step, "benefit_info": self.old_node_benefit_info}
        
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
        
        if terminated or truncated or (self.step_index >= self.max_steps):
            # 进行最终评估
            evaluation_info = self.base_env.stage_evaluation()
            self.final_score = evaluation_info
            reward += self.stage_reward_function(self.stage_evaluation_infos[-1]) if self.stage_evaluation_infos else 0
            info["benefit_info"] = evaluation_info
            for key, value in self.reward_wights.items():
                info["weight_"+key] = value
        
        return obs, reward, terminated, truncated, info

    def action_step(self, llm_action):
        """
        Example action:
        {
            "summary": "Install 3 fast chargers at node 1",
            "answer": "A"
        }
        """
        self.trajectory_history.append(llm_action)
        self.previous_action = self._parse_decision(llm_action)
        action = self._parse_decision(llm_action)
        action = self.convert_llm_action_to_env_action(action)
        # 连续错误3次后，默认创建一个充电站
        if action == -1:
            self.fault_times += 1
            if self.fault_times > 2:
                action = 0  # Default to creating by coverage if too many invalid actions
                self.fault_times = 0
            else:
                text_obs = self._generate_llm_observation()
                return text_obs, 0, False, False, {"benefit_info": self.new_node_benefit_info, "available_actions": ["A", "B", "C", "D", "E"], "stage_plan": self.stage_plans[self.stage_step], "k": self.stage_step}
        # Reset fault times on valid action
        self.fault_times = 0
        print(f"LLM action: {llm_action}, converted to env action: {action}")
        obs, reward, terminated, truncated, info = self.base_env.step(action)
        if self.new_node_benefit_info is not None:
            self.old_node_benefit_info = self.new_node_benefit_info
        self.new_node_benefit_info = info["benefit_info"]
        text_obs = self._generate_llm_observation()
        info["available_actions"] = ["A", "B", "C", "D", "E"]
        info["stage_plan"] = self.stage_plans[self.stage_step]
        info["k"] = self.stage_step
        info["success"] = int(terminated)
        return text_obs, reward, terminated, truncated, info

    def render(self):
        return self.base_env.render()

    def get_location_data_text(self, nodes):       
        for station in nodes:
            
            if "covered" not in station[1]:
                cover = ef.node_coverage(self.base_env.plan_instance.plan, station[0])
                station[0][1]["covered"]=cover
                station = (station[0][0],station[0][1],station[2])

            if station:
                wait_times = station[2]["D_s"] * station[2]["W_s"] if len(station) > 2 else 0
                charging_times = station[2]["D_s"] / station[2]["service rate"] if len(station) > 2 else 0
                text = ""
                text += f"Station {station[0]}:\n"
                text += f"  Location: {station[1]['x']:.3f},{station[1]['y']:.3f}\n"
                text += f"  Demand: {station[1]['demand']:.2f}\n"
                text += f"  Coverage: {station[1]['covered']:.2f}\n"
                text += f"  Wait Time: {wait_times*1000:.2f}\n" if len(station) > 2 else "  Wait Time: NaN\n"
                text += f"  Charging Time: {charging_times*1000:.2f}\n" if len(station) > 2 else "  Charging Time: NaN\n"

        return text

#     def _get_task_info(self, data_text):
#         task_info = {
#             "task_description": "We are tasked with determining the optimal location for a new electric vehicle (EV) charging station to maximize benefits by effectively meeting demand.",
#             "data_schema": "- Coverage: The expected coverage of the charging station after placement.\n- Demand: The number of nearby vehicles requiring charging.\n- Distance: The average distance to nearby existing charging stations.\n- Waiting Time: The average waiting time at nearby existing charging stations. NaN indicates no station nearby and the highest waiting time.\n- Charging Time: The average charging time at nearby existing charging stations. NaN indicates no station nearby and with the highest charging time.",
#             "domain_knowledge": "- Higher expected coverage indicates a more sufficient supply after placement.\n- Higher demand suggests greater potential benefits.\n- Longer average distance to existing charging stations indicates a greater need for new stations nearby.\n- You MUST first prioritize maximizing coverage, while reducing overall travel, waiting, and charging time is of secondary importance.",
#             "task_target": "identify which location would deliver the most substantial benefits for an EV charging station, focusing on enhancing overall station coverage, minimizing overall travel time, reducing overall waiting time, and reducing overall charging time. You can ONLY select one location to build the new station.",
#             "task_output_type": "decision",
#             "action_space": "- A: Create by coverage: Select the node with the lowest coverage and create a new charging station.\n - B: Create by demand: Select the node with the highest weakened demand and create a new charging station.\n- C: Add by coverage: Add one charger to an existing station selected by lowest coverage.\n- D: Add by demand: Add one charger to an existing station selected by highest demand.\n- E: Relocate charger: Move one charger from the lowest-benefit station to the station with the highest waiting and charging time."
#         }
#         template = """
#         You are an expert in spatiotemporal analysis with a focus on urban management tasks. 
# Apply your domain knowledge and reasoning abilities to answer the following question.

# ## Task
# Determine the optimal action to maximize benefits of EV charging station placement, prioritizing coverage first, then minimizing travel, waiting, and charging time.

# ## Data Schema
# - Coverage: Expected coverage after placement.
# - Demand: Number of nearby vehicles needing charging.
# - Distance: Avg distance to existing stations.
# - Waiting Time: Avg waiting time at existing stations (NaN = no station nearby, highest wait).
# - Charging Time: Avg charging time at existing stations (NaN = no station nearby, highest charge time).

# ## Data
# <data_text>

# ## environment change 
# <environment>

# ## Domain Knowledge
# - Prioritize maximizing **coverage**.
# - Secondary: minimize travel, waiting, charging time.
# - High demand = higher potential benefit.
# - Long distance to stations = greater need.

# ## Actions
# A: Create by coverage — build at node with lowest coverage  
# B: Create by demand — build at node with highest demand  
# C: Add by coverage — add charger at station with lowest coverage  
# D: Add by demand — add charger at station with highest demand  
# E: Relocate charger — move charger from lowest-benefit station to highest-need station  

# ## Instruction 
# ou must first provide your detailed reasoning inside <think> tags. \n And then provide ONLY a valid JSON inside <answer> tags, like:\
# {
# "summary": "YOUR_SUMMARY"
# "answer": "<A|B|C|D|E>",  
# }
# IMPORTANT: The <answer> tag must contain only the JSON object, no other text.
# Limit response to 500 words.
#         """

#         obs = template.replace("<data_text>", data_text)\
#                     .replace("<environment>", self.get_env_change_text())
#         obs = obs.strip()
#         return obs
    def _get_task_info(self, data_text):
        obs = self.get_env_change_text()
        obs += data_text
        return obs

    def get_env_change_text(self):
        old_node_benefit_info = self.old_node_benefit_info
        new_node_benefit_info = self.new_node_benefit_info
        new_node = self.previous_action
        if new_node not in ["A", "B", "C", "D", "E"]:
            return f"Because your last action {self.previous_action} is not valid, the environment will not change. Please generate a valid response."
        
        if self.new_node_benefit_info is None:
            text  = (f"Environment initialized with existing stations, initial state:\n"
                    f"Benefit: {round(old_node_benefit_info['cov'], 2)}, Cost: {round(old_node_benefit_info['cos'], 2)}, "
                    f"Waiting Time: {round(old_node_benefit_info['wat'], 2)}, Charging Time: {round(old_node_benefit_info['chg'], 2)}, "
                    f"Travel Time: {round(old_node_benefit_info['tra'], 2)}.\n")
            self.new_node_benefit_info = old_node_benefit_info

            return text

        text = (f"Note that a negative value indicates adverse effects, while a positive value signifies benefits.\n"
                f"After you last action {new_node}, the enviromant has been changed:\n"
                f"Coverage: {round(old_node_benefit_info['cov'], 2)}, Coverage Increase: {round((new_node_benefit_info['cov'] - old_node_benefit_info['cov']) * 100 / old_node_benefit_info['cov'], 2)}%, "
                f"Cost: {round(old_node_benefit_info['cos'], 2)}, Cost Decrease: {round((old_node_benefit_info['cos'] - new_node_benefit_info['cos']) * 100 / old_node_benefit_info['cos'], 2)}%, "
                f"Waiting Time: {round(old_node_benefit_info['wat'], 2)}, Waiting Time Decrease: {round((old_node_benefit_info['wat'] - new_node_benefit_info['wat']) * 100 / old_node_benefit_info['wat'], 2)}%, "
                f"Charging Time: {round(old_node_benefit_info['chg'], 2)}, Charging Time Decrease: {round((old_node_benefit_info['chg'] - new_node_benefit_info['chg']) * 100 / old_node_benefit_info['chg'], 2)}%,"
                f"Travel Time: {round(old_node_benefit_info['tra'], 2)}, Travel Time Decrease: {round((old_node_benefit_info['tra'] - new_node_benefit_info['tra']) * 100 / old_node_benefit_info['tra'], 2)}%.\n") 

        return text

    def _generate_llm_observation(self):
        cov_min_nodes = self._get_top_nodes(metric="coverage", with_station=False, top_k=1)
        dem_max_nodes = self._get_top_nodes(metric="demand", with_station=False, top_k=1)
        cov_min_stations = self._get_top_nodes(metric="coverage", with_station=True, top_k=1)
        dem_max_stations = self._get_top_nodes(metric="demand", with_station=True, top_k=1)
        low_benefit_stations = self._get_bottom_stations_by_benefit(top_k=1)
        high_need_station = self._get_highest_neediness_station(top_k=1)

        obs_text = "The current environment state:\n"
        obs_text += "The free node with the lowest coverage:\n" + self.get_location_data_text(cov_min_nodes) + "\n\n" 
        obs_text += "The free node with the highest weakened demand:\n" + self.get_location_data_text(dem_max_nodes) + "\n\n"
        obs_text += "The existing station with lowest coverage:\n" + self.get_location_data_text(cov_min_stations) + "\n\n"
        obs_text += "The existing station selected by highest demand\n" + self.get_location_data_text(dem_max_stations) + "\n\n"
        obs_text += "The lowest-benefit station:\n" + self.get_location_data_text(low_benefit_stations) + "\n\n" if low_benefit_stations else "NaN\n"
        obs_text += "The station with the highest waiting and charging time.:\n" +self.get_location_data_text(high_need_station) + "\n\n"
        obs_text = self._get_task_info(obs_text)
        return obs_text

    def _get_top_nodes(self, metric="coverage", with_station=False, top_k=5):
        node_list = self.base_env.node_list
        station_ids = set(s[0][0] for s in self.base_env.plan_instance.plan)

        def has_station(node): return node[0] in station_ids

        filtered = [
            node for node in node_list if has_station(node) == with_station
        ]

        if metric == "coverage":
            # lowest coverage first
            ranked = sorted(
                filtered, key=lambda n: n[1].get("covered", 0), reverse=False
            )
        elif metric == "demand":
            # highest demand first
            ranked = sorted(
                filtered, key=lambda n: n[1].get("demand", 0), reverse=True
            )
        else:
            raise ValueError("Unsupported metric")

    
        return ranked[:top_k] if len(ranked) >= top_k else ranked

    def _get_bottom_stations_by_benefit(self, top_k=3):
        steal_plan = [s for s in self.base_env.plan_instance.plan if s[0] not in self.base_env.plan_instance.existing_plan]
        plan_list = [station[0][0] for station in steal_plan]
        my_occupied_list = [node for node in self.base_env.node_list if node[0] in plan_list]

        def benefit(station):
            return station[1]["upper bound"]

        ranked = sorted(my_occupied_list, key=benefit)
        return ranked[:top_k] if ranked else None
    
    def _get_highest_neediness_station(self, top_k=3):
        """
        Returns the station with the highest neediness (wait_time+charging_time).
        """
        plans = [s for s in self.base_env.plan_instance.plan]

        def neediness(station):
            charg_time = station[2]["D_s"] / station[2]["service rate"]
            wait_time = station[2]["D_s"] * station[2]["W_s"]
            neediness = (wait_time + charg_time)
            return neediness

        ranked = sorted(plans, key=neediness, reverse=True)
        return ranked[:top_k] if ranked else None
