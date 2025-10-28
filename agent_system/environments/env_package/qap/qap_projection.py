from typing import List, Tuple
import re


def qap_projection(actions: List[str]) -> Tuple[List[str], List[int]]:
    """
    Parse LLM output to extract facility-location assignment actions.
    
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
                if _is_valid_qap_action(extracted_content):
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


def _is_valid_qap_action(action_str: str) -> bool:
    """
    Validate if action string follows QAP format.
    
    Valid formats:
    - "facility_X -> location_Y"
    - "X -> Y" 
    - "X-Y"
    - "X Y" (space separated)
    """
    action_str = action_str.strip().lower()
    
    # Check for arrow format: "facility_X -> location_Y" or "X -> Y"
    if '->' in action_str:
        parts = action_str.split('->')
        if len(parts) == 2:
            left_part = parts[0].strip()
            right_part = parts[1].strip()
            
            # Extract numbers from both parts
            left_numbers = re.findall(r'\d+', left_part)
            right_numbers = re.findall(r'\d+', right_part)
            
            if left_numbers and right_numbers:
                try:
                    int(left_numbers[0])
                    int(right_numbers[0])
                    return True
                except ValueError:
                    return False
    
    # Check for dash format: "X-Y"
    elif '-' in action_str:
        parts = action_str.split('-')
        if len(parts) == 2:
            left_numbers = re.findall(r'\d+', parts[0].strip())
            right_numbers = re.findall(r'\d+', parts[1].strip())
            
            if left_numbers and right_numbers:
                try:
                    int(left_numbers[0])
                    int(right_numbers[0])
                    return True
                except ValueError:
                    return False
    
    # Check for space format: "X Y"
    elif ' ' in action_str:
        parts = action_str.split()
        if len(parts) == 2:
            left_numbers = re.findall(r'\d+', parts[0])
            right_numbers = re.findall(r'\d+', parts[1])
            
            if left_numbers and right_numbers:
                try:
                    int(left_numbers[0])
                    int(right_numbers[0])
                    return True
                except ValueError:
                    return False
    
    return False
