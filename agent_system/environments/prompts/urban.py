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

URBAN_TEMPLATE_WITH_PLAN = """
You are an expert agent in the Urban Planning Environment. Your task: {task_description}  
Goal: {task_target}

Data schema provided:
{data_schema}

Domain knowledge and current stage plan:
{domain_knowledge}

You are at step {current_step}, stage {k}. Your plan for this stage:
{stage_plan}

Observation:
{data_text}

Action definitions:
- Full action space: {action_space}
- Admissible actions: [{actions}]

Now it's your turn to take an action.
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags. 
Once you've finished your reasoning, you should choose an admissible action for the current step and present it within <action> </action> tags.

Limit your response to a maximum of 500 characters.
"""

URBAN_TEMPLATE_WITH_PLANs=[
"""
You are an expert agent in the Urban Planning Environment. Your task: {task_description}  
Goal: {task_target}

Data schema provided:
{data_schema}

Domain knowledge and current stage plan:
{domain_knowledge}

You are at step {current_step}, stage {k}. Your plan for this stage:
{stage_plan}

Observation:
{data_text}

Action definitions:
- Full action space: {action_space}
- Admissible actions: [{actions}]

Instructions:
1. Enclose your step-by-step reasoning in <think>...</think> tags.  
2. After reasoning, select one admissible action and wrap it in <action>...</action> tags.  
3. Keep your entire response under 500 characters.

Now, proceed.
""",
"""
You are an expert urban planner. Your current objective is: {task_description}  
Target outcome: {task_target}

Data schema:
{data_schema}

Relevant knowledge and current plan:
{domain_knowledge}
Stage {k}, Step {current_step} | Plan: {stage_plan}

Your observation:
{data_text}

Available actions: [{actions}]  
Full action space: {action_space}

Analyze carefully within <think></think>. Then, commit to a single action inside <action></action>. Response must not exceed 500 characters.""",
"""
You are a decision-making agent embedded in the {k}th stage of an urban planning simulation.  
Mission: {task_description}  
End goal: {task_target}

Data format reference:
{data_schema}

Expert knowledge & planning guidance:
{domain_knowledge}

Current step: {current_step}  
Stage plan: {stage_plan}  
Observed data:
{data_text}

Your admissible options are: [{actions}]  
(See action space for reference: {action_space})

Analyze carefully within <think></think>. Then, commit to a single action inside <action></action>. Response must not exceed 500 characters.
""",
"""
Your task: {task_description}  
Your goal: {task_target}

Stage: {k}, Step: {current_step}  
Current plan: {stage_plan}  
Domain knowledge: {domain_knowledge}

Data schema:
{data_schema}  
Observation:
{data_text}

Action space: {action_space}  
Valid actions now: [{actions}]

Steps:  
<think> Reason through what should be done next. </think>  
<action> Choose and present the most appropriate action. </action>

Total length: ≤ 500 characters.
""",
"""
Let’s begin stage {k}, step {current_step} of your urban planning mission.  
Task: {task_description}  
Goal: {task_target}

You are given the following:
- Data schema: {data_schema}
- Domain knowledge: {domain_knowledge}
- Stage plan: {stage_plan}
- Observation: {data_text}

Action options: [{actions}]  
(Full action space: {action_space})

Analyze carefully within <think></think>. Then, commit to a single action inside <action></action>. Response must not exceed 500 characters.
"""
]

URBAN_REFLECT_TEMPLATE = """You have just completed stage {k} of your urban planning task. Let’s focus on what was effective.

- Environment: {task_description}  
- Goal: {task_target}

Here's a summary of this stage:
{last_stage_actions}
{data_text}

Think about:
- Which decisions contributed most to progress?
- What patterns of success emerged?

Now reflect on the past stage and generate your summary.
Start your reasoning within <think> </think> tags, summarizing the key insights, mistakes, and successes of your actions. Consider how these insights can inform your future actions in the next stage.
After that, provide your summary within <action> </action> tags, which should be a concise reflection on the stage.
The reflection should be concise and focused, no more than 3 sentences.
"""

URBAN_REFLECT_TEMPLATEs=[
"""Stage {k} is complete. Take a moment to celebrate what went well.

Environment snapshot:
- Task: {task_description}
- Goal: {task_target}

Stage performance:
{last_stage_actions}
{data_text}

Focus your reflection on achievements, good decisions, and positive outcomes.

Instructions:  
1. In `<think>`, your answer should include what worked well and why those strategies were effective.  
2. In `<action>`, summarize your positive insights and key takeaways in no more than 3 sentences.  
3. Focus on strengths—no need to mention failures.  
4. Keep the full response under 500 characters.""",
"""You have just completed stage {k} of your urban planning task. Let’s focus on what was effective.

- Environment: {task_description}  
- Goal: {task_target}

Here's a summary of this stage:
{last_stage_actions}
{data_text}

Think about:
- Which decisions contributed most to progress?
- What patterns of success emerged?

Instructions:  
1. In `<think>`, your answer should include key decisions, their underlying logic, and the outcomes they led to.  
2. In `<action>`, your answer should include a concise evaluation summary (≤ 3 sentences).  
3. Avoid repeating details.  
4. Keep the total response under 500 characters.""",
"""You’ve finished stage {k} in your ongoing urban planning challenge.  
Let’s pause to reflect.

Environment in brief:
- What you’re doing: {task_description}  
- What you aim to achieve: {task_target}

Here’s what happened during this stage:
{last_stage_actions}
{data_text}

Now ask yourself:
- What went right?
- What went wrong?
- What should change next?

Write your thoughts in:
<think> ... </think>  
Then give a short summary (≤ 3 sentences) in:
<action> ... </action>
""",
"""Stage {k} is now complete in your multi-stage urban planning process.

Mission Summary:
- Task: {task_description}  
- Goal: {task_target}

Stage outcome details:
{last_stage_actions}
{data_text}

Focus on reflection that supports progress toward the main goal.  
1. Within `<think>` tags, reason through the effectiveness of your decisions, their alignment with the goal, and possible improvements.  
2. Within `<action>` tags, write a compact summary (≤ 3 sentences) that encapsulates your evaluation.

Structure:
<think> ... </think>  
<action> ... </action>
""",
"""Stage {k} has ended. Now it’s time to evaluate this phase strategically.

Environment overview:
- Task: {task_description}
- Goal: {task_target}

What happened:
{last_stage_actions}
{data_text}

Analyze the planning logic, action choices, and alignment with objectives.

Instructions:  
1. In `<think>`, your answer should include key decisions, their underlying logic, and the outcomes they led to.  
2. In `<action>`, your answer should include a concise evaluation summary (≤ 3 sentences).  
3. Avoid repeating details.  
4. Keep the total response under 500 characters.
"""
]

URBAN_PLAN_TEMPLATE = """
You are a strategic planner operating in the {env_name} environment. Your mission is to review past decisions and develop a concise, high‑level strategy for the next steps.

Environment overview:
- Description: {task_description}  
- Goal: {task_target}

Inputs:
- Initial plan: {initial_plan}  
- Previous plans:
{previous_plans}  
{data_text}

Based on this, reason step-by-step to identify key patterns, mistakes, or improvements. Then, propose a concise plan that guides future actions effectively.

Now consider on this feedback and generate a strategic plan for the next stage.
Start your reasoning within <think> </think> tags, analyzing the decision trace and feedback to identify key insights and areas for improvement.
After that, provide your updated plan within <action> </action> tags, which should be a concise summary of your strategic plan for the next stage.
The plan should be expressed in natural language and concise (no more than 3 sentences).
"""
URBAN_PLAN_TEMPLATEs=[
    """You are a strategic planner operating in the {env_name} environment. Your goal is to reflect on the consequences of past actions and form a forward-looking plan.

Environment overview:
- Description: {task_description}  
- Goal: {task_target}

Inputs:
- Initial plan: {initial_plan}  
- Previous plans:
{previous_plans}  
{data_text}

Ask yourself:
- What actions led to meaningful outcomes?
- Which decisions caused inefficiencies?
- Are there overlooked factors or constraints?

Instructions:  
1. In `<think>`, your answer should include key mistakes, flaws, or missed opportunities in previous plans, and how to correct them.  
2. In `<action>`, your answer should include an improved next-stage plan (≤ 3 sentences) based on that reflection.  
3. Do not repeat your reasoning.  
4. Keep the total response under 500 characters.
""",
    """You are an expert strategist in the {env_name} environment. It’s time to improve your planning through targeted reflection.

Environment summary:
- Description: {task_description}  
- Goal: {task_target}

Your reference materials:
- Initial plan: {initial_plan}  
- Plan history:
{previous_plans}  
{data_text}

Ask:
- What didn’t go as expected?
- Were any key constraints ignored?
- Which plans proved ineffective, and why?

Instructions:  
1. In `<think>`, your answer should include key mistakes, flaws, or missed opportunities in previous plans, and how to correct them.  
2. In `<action>`, your answer should include an improved next-stage plan (≤ 3 sentences) based on that reflection.  
3. Do not repeat your reasoning.  
4. Keep the total response under 500 characters.
""",
"""You are a strategic planner in the {env_name} environment. Build on what’s working and steer future planning with intention.

Environment context:
- Task: {task_description}  
- Goal: {task_target}

Planning references:
- Initial strategy: {initial_plan}  
- Historical plans:
{previous_plans}  
{data_text}

Reflect on:
- What patterns contributed to positive outcomes?
- Which strategies aligned well with the goal?
- How can current momentum be preserved or scaled?

Instructions:  
1. In `<think>`, your answer should include past strengths, successful patterns, and reusable strategies relevant to the current stage.  
2. In `<action>`, your answer should include a concise plan (≤ 3 sentences) that builds directly on those successes.  
3. Avoid repeating your reasoning.  
4. Keep the full response under 500 characters.
""",
"""As the strategic planner for {env_name}, your responsibility is to revise your plan for the next stage by identifying trade-offs and priority areas.

Environment overview:
- Task: {task_description}  
- Goal: {task_target}

Reference data:
- Initial plan: {initial_plan}  
- Previous strategies:
{previous_plans}  
{data_text}

Ask yourself:
- What objectives must be prioritized right now?
- What constraints are most binding?
- Where can resources be most effectively allocated?

Instructions:  
1. In `<think>`, your answer should include key objectives, trade-offs, constraints, and what to prioritize now vs. later—with a brief justification.  
2. In `<action>`, your answer should include a concise plan (≤ 3 sentences) focused on top priorities and next actions.  
3. Do not repeat your reasoning.  
4. Keep the total length under 500 characters.
"""
]

