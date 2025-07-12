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