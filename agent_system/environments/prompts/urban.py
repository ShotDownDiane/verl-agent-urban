URBAN_TEMPLATE = """
You are an expert agent operating in the Urban Planning Environment. Your task is to: {task_description}, and your goal is {task_target}.
Environment will provide you with the following data schema:
{data_schema}

Before taking any action, you should consider the following domain knowledge: 
{domain_knowledge}

You are now at step {current_step} and your current observation is:
{data_text}

Your action space is defined as follows:
{action_space}
Your admissible actions of the current situation are: [{actions}].

Now it's your turn to take an action.
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags. 
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
Limit your response to a maximum of 500 characters.
"""

URBAN_TEMPLATE = """
You are an expert agent operating in the Urban Planning Environment. Your task is to: {task_description}, and your goal is: {task_target}.

Environment will provide you with the following data schema:
{data_schema}

Before taking any action, you should consider the following domain knowledge: 
{domain_knowledge}

You are now at step {current_step} in stage {k} of a multi-stage urban planning task, and your stage plan is:
{stage_plan}

Now, your observation is:
{data_text}

Your action space is defined as follows:
{action_space}
Your admissible actions in the current situation are: [{actions}].

Now it's your turn to take an action.
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags. 
Once you've finished your reasoning, you should choose an admissible action for the current step and present it within <action> </action> tags.

Limit your response to a maximum of 500 characters.
"""

URBAN_REFLECT_TEMPLATE = """You have just completed stage {k} of a multi-stage urban planning task.
Your task is to reflect on the actions taken, the rewards received, and the overall effectiveness of your strategies in this stage.
Your current environment description is: {task_description}
Your environment goal is: {task_target}
Your domain knowledge is: {domain_knowledge}
Your environment action space is: {action_space}
Here is what happened during stage {k}:
- Trajectory of actions: {trajectory}
- Stage reward summary: {reward_summary}

your previous reflections are:
{optional_previous_reflections}

Now reflect on the past stage and generate your summary.
Start your reasoning within <think> </think> tags, summarizing the key insights, mistakes, and successes of your actions. Consider how these insights can inform your future actions in the next stage.
After that, provide your summary within <action> </action> tags, which should be a concise reflection on the stage.
The reflection should be concise and focused, no more than 3 sentences.
"""

URBAN_PLAN_TEMPLATE = """
You are a strategic planner operating in the {env_name} environment. Your task is to reflect on the past decision-making process and develop a high-level plan for the next few steps.

Current environment description: {task_description}
Environment goal: {task_target}
Environment domain knowledge: {domain_knowledge}
Environment evaluation metrics: {reward_summary}

Your initial plan for the task is : {initial_plan}
Your previous plans are:
{previous_plans}

You will be given the recent environment feedback. 
{feedback_summary}

Based on this, reason step-by-step to identify key patterns, mistakes, or improvements. Then, propose a concise plan that guides future actions effectively.

Now consider on this feedback and generate a strategic plan for the next stage.
Start your reasoning within <think> </think> tags, analyzing the decision trace and feedback to identify key insights and areas for improvement.
After that, provide your updated plan within <action> </action> tags, which should be a concise summary of your strategic plan for the next stage.
The plan should be expressed in natural language and concise (no more than 3 sentences).
"""


