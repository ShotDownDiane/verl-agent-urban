from typing import List, Tuple
import re


def tdspp_projection(actions: List[str]) -> Tuple[List[str], List[int]]:
    """
    解析LLM输出以提取节点选择动作。
    
    Args:
        actions: 包含<action>标签的LLM输出字符串列表
        
    Returns:
        processed_actions: 解析后的动作字符串列表
        valids: 有效性标志列表 (1为有效, 0为无效)
    """
    processed_actions = []
    valids = []
    
    for i, action in enumerate(actions):
        original_str = action
        action = action.lower()
        
        # 提取<action>...</action>标签内容
        start_tag = "<action>"
        end_tag = "</action>"
        start_idx = action.find(start_tag)
        end_idx = action.find(end_tag)
        
        valid = 0
        parsed_action = ""
        
        try:
            if start_idx == -1 or end_idx == -1:
                # 未找到有效的action标签
                parsed_action = action[-30:] if len(action) > 30 else action
            else:
                # 提取动作内容
                extracted_content = action[start_idx + len(start_tag):end_idx].strip()
                parsed_action = extracted_content
                
                # 验证动作格式
                if _is_valid_tdspp_action(extracted_content):
                    valid = 1
                else:
                    valid = 0
            
        except Exception:
            parsed_action = action[-30:] if len(action) > 30 else action
            valid = 0
        
        # 检查推理标签
        think_start_idx = original_str.find("<think>")
        think_end_idx = original_str.find("</think>")
        if think_start_idx == -1 or think_end_idx == -1:
            valid = 0
        
        processed_actions.append(parsed_action)
        valids.append(valid)
    
    return processed_actions, valids


def _is_valid_tdspp_action(action_str: str) -> bool:
    """
    验证动作字符串是否符合TDSPP格式。
    
    有效格式:
    - "node_X"
    - "move_to_X" 
    - "X" (仅数字)
    """
    action_str = action_str.strip().lower()
    
    # 检查node格式: "node_X"
    if action_str.startswith("node_"):
        node_part = action_str[5:]  # 移除"node_"前缀
        # 确保node_part只包含数字
        if node_part.isdigit():
            return True
    
    # 检查move_to格式: "move_to_X"
    elif action_str.startswith("move_to_"):
        move_part = action_str[8:]  # 移除"move_to_"前缀
        # 确保move_part只包含数字
        if move_part.isdigit():
            return True
    
    # 检查纯数字格式: "X"
    else:
        # 确保整个字符串只包含数字
        if action_str.isdigit():
            return True
    
    return False