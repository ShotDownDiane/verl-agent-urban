from typing import List, Tuple
import re


def mclp_projection(actions: List[str]) -> Tuple[List[str], List[int]]:
    """
    Parse LLM output to extract facility selection actions.
    
    Args:
        actions: List of LLM output strings containing <action> tags
        
    Returns:
        processed_actions: List of parsed action strings
        valids: List of validity flags (1 for valid, 0 for invalid)
    """
    processed_actions = []
    valids = []
    
    for i, action in enumerate(actions):
        original_str = action
        action = action.lower()
        
        # Extract content within <action>...</action> tags
        start_tag = "<action>"
        end_tag = "</action>"
        start_idx = action.find(start_tag)
        end_idx = action.find(end_tag)
        
        valid = 0
        parsed_action = ""
        
        try:
            if start_idx == -1 or end_idx == -1:
                # No valid action tags found
                parsed_action = action[-30:] if len(action) > 30 else action
            else:
                # Extract action content
                extracted_content = action[start_idx + len(start_tag):end_idx].strip()
                parsed_action = extracted_content
                
                # Validate action format
                if _is_valid_mclp_action(extracted_content):
                    valid = 1
                else:
                    valid = 0
            
        except Exception:
            parsed_action = action[-30:] if len(action) > 30 else action
            valid = 0
        
        # Check for reasoning tags
        think_start_idx = original_str.find("<think>")
        think_end_idx = original_str.find("</think>")
        if think_start_idx == -1 or think_end_idx == -1:
            valid = 0
        
        processed_actions.append(parsed_action)
        valids.append(valid)
    
    return processed_actions, valids


def _is_valid_mclp_action(action_str: str) -> bool:
    """
    Validate if action string follows MCLP format.
    
    Valid formats:
    - "facility_X"
    - "select_X" 
    - "X" (just the number)
    """
    action_str = action_str.strip().lower()
    
    # Check for facility format: "facility_X"
    if action_str.startswith("facility_"):
        facility_part = action_str[9:]  # Remove "facility_" prefix
        numbers = re.findall(r'\d+', facility_part)
        if numbers:
            try:
                int(numbers[0])
                return True
            except ValueError:
                return False
    
    # Check for select format: "select_X"
    elif action_str.startswith("select_"):
        select_part = action_str[7:]  # Remove "select_" prefix
        numbers = re.findall(r'\d+', select_part)
        if numbers:
            try:
                int(numbers[0])
                return True
            except ValueError:
                return False
    
    # Check for plain number format: "X"
    else:
        numbers = re.findall(r'\d+', action_str)
        if numbers and len(action_str.strip()) == len(numbers[0]):
            try:
                int(numbers[0])
                return True
            except ValueError:
                return False
    
    return False
