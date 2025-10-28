#!/usr/bin/env python3
"""
Test script for QAP environment implementation.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qap_projection import qap_projection
from qap_envs import build_qap_envs
from env_manager import UrbanEnvironmentManager

import numpy as np


def test_qap_environment():
    """Test QAP environment functionality."""
    print("Testing QAP Environment...")
    
    # Test 1: Basic environment creation
    print("\n1. Testing environment creation...")
    try:
        envs = build_qap_envs(seed=42, env_num=1, group_n=1, 
                            env_kwargs={"n_facilities": 10, "max_steps": 10})
        print("✓ Environment created successfully")
    except Exception as e:
        print(f"✗ Environment creation failed: {e}")
        return False
    
    # Test 2: Environment manager integration
    print("\n2. Testing environment manager integration...")
    try:
        env_manager = UrbanEnvironmentManager(envs, qap_projection, "qap")
        print("✓ Environment manager created successfully")
    except Exception as e:
        print(f"✗ Environment manager creation failed: {e}")
        return False
    
    # Test 3: Environment reset
    print("\n3. Testing environment reset...")
    try:
        obs, infos = env_manager.reset()
        print(f"✓ Environment reset successful")
        print(f"  - Observation type: {type(obs['text'])}")
        print(f"  - Number of environments: {len(obs['text'])}")
        print(f"  - Available actions: {len(infos[0]['available_actions'])}")
    except Exception as e:
        print(f"✗ Environment reset failed: {e}")
        return False
    
    # Test 4: Action projection
    print("\n4. Testing action projection...")
    try:
        test_actions = [
            "<think>I need to assign facility 0 to location 1</think><action>facility_0 -> location_1</action>",
            "<think>Assign facility 1 to location 0</think><action>1 -> 0</action>",
            "<think>Invalid action</think><action>invalid</action>"
        ]
        
        processed_actions, valids = qap_projection(test_actions)
        print(f"✓ Action projection successful")
        print(f"  - Processed actions: {processed_actions}")
        print(f"  - Validity flags: {valids}")
        
        # Check if first two are valid
        if valids[0] == 1 and valids[1] == 1 and valids[2] == 0:
            print("✓ Action validation working correctly")
        else:
            print("✗ Action validation not working correctly")
            return False
            
    except Exception as e:
        print(f"✗ Action projection failed: {e}")
        return False
    
    # Test 5: Environment step
    print("\n5. Testing environment step...")
    try:
        valid_action = "<think>Assign facility 0 to location 1</think><action>facility_0 -> location_1</action>"
        obs, rewards, dones, infos = env_manager.step([valid_action])
        
        print(f"✓ Environment step successful")
        print(f"  - Reward: {rewards[0]}")
        print(f"  - Done: {dones[0]}")
        print(f"  - Action valid: {infos[0]['is_action_valid']}")
        
        # Check if reward is reasonable (should be negative for cost)
        if rewards[0] <= 0:
            print("✓ Reward calculation appears correct")
        else:
            print("✗ Reward calculation may be incorrect")
            
    except Exception as e:
        print(f"✗ Environment step failed: {e}")
        return False
    
    # Test 6: Complete episode
    print("\n6. Testing complete episode...")
    try:
        obs, infos = env_manager.reset()
        step_count = 0
        total_reward = 0
        
        while not np.array(dones).any() and step_count < 15:
            # Get available actions
            available_actions = infos[0]['available_actions']
            if not available_actions:
                break
                
            # Choose first available action
            action = available_actions[0]
            llm_action = f"<think>Choosing {action}</think><action>{action}</action>"
            
            obs, rewards, dones, infos = env_manager.step([llm_action])
            total_reward += rewards[0]
            step_count += 1
            
            print(f"  Step {step_count}: Reward = {rewards[0]:.2f}, Done = {dones[0]}")
        
        print(f"✓ Episode completed in {step_count} steps")
        print(f"  - Total reward: {total_reward:.2f}")
        print(f"  - Final cost: {infos[0]['current_cost']:.2f}")
        
    except Exception as e:
        print(f"✗ Complete episode test failed: {e}")
        return False
    
    print("\n🎉 All tests passed! QAP environment is working correctly.")
    return True


if __name__ == "__main__":
    success = test_qap_environment()
    if not success:
        sys.exit(1)
