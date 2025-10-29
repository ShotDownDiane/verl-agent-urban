#!/usr/bin/env python3
"""
Test script for MCLP environment functionality.
"""

import numpy as np
import sys
import os

# Add the parent directory to the path to import the modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import using absolute imports
from mclp_env import MCLPEnvironment
from mclp_llm_wrapper import LLMWrapperEnv
from mclp_projection import mclp_projection
from Data.generate_instances import generate_random_mclp, validate_mclp_instance


def test_instance_generation():
    """Test MCLP instance generation."""
    print("Testing instance generation...")
    
    # Test random instance generation
    instance = generate_random_mclp(
        n_demands=10,
        n_facilities=8,
        budget=20.0,
        coverage_radius=15.0,
        seed=42
    )
    
    assert validate_mclp_instance(instance), "Generated instance is invalid"
    assert len(instance['demand_points']) == 10, "Wrong number of demand points"
    assert len(instance['facility_candidates']) == 8, "Wrong number of facilities"
    assert instance['coverage_matrix'].shape == (10, 8), "Wrong coverage matrix shape"
    
    print("✓ Instance generation test passed")


def test_core_environment():
    """Test core MCLP environment."""
    print("Testing core environment...")
    
    # Generate test instance
    instance = generate_random_mclp(
        n_demands=5,
        n_facilities=4,
        budget=10.0,
        coverage_radius=10.0,
        seed=42
    )
    
    # Create environment
    env = MCLPEnvironment(
        demand_points=instance['demand_points'],
        facility_candidates=instance['facility_candidates'],
        coverage_matrix=instance['coverage_matrix'],
        budget=instance['budget'],
        coverage_radius=instance['coverage_radius'],
        max_steps=5
    )
    
    # Test reset
    obs, info = env.reset()
    assert isinstance(obs, str), "Observation should be string"
    assert 'Budget:' in obs, "Observation should contain budget info"
    assert len(info['available_facilities']) > 0, "Should have available facilities"
    
    # Test valid action
    available_facilities = env._get_available_facilities()
    if available_facilities:
        facility_id = available_facilities[0]
        action = f"facility_{facility_id}"
        
        obs, reward, terminated, truncated, info = env.step(action)
        assert isinstance(reward, float), "Reward should be float"
        assert reward >= 0, "Reward should be non-negative"
        assert len(env.selected_facilities) == 1, "Should have selected one facility"
        assert env.remaining_budget < instance['budget'], "Budget should be reduced"
    
    print("✓ Core environment test passed")


def test_llm_wrapper():
    """Test LLM wrapper environment."""
    print("Testing LLM wrapper...")
    
    env = LLMWrapperEnv(
        n_demands=5,
        n_facilities=4,
        budget=10.0,
        coverage_radius=10.0,
        seed=42
    )
    
    # Test reset
    obs, info = env.reset()
    assert isinstance(obs, str), "Observation should be string"
    assert 'episode' in info, "Info should contain episode number"
    
    # Test step
    available_facilities = env.get_available_facilities()
    if available_facilities:
        facility_id = available_facilities[0]
        action = f"facility_{facility_id}"
        
        obs, reward, terminated, truncated, info = env.step(action)
        assert isinstance(reward, float), "Reward should be float"
        assert 'episode' in info, "Info should contain episode number"
    
    print("✓ LLM wrapper test passed")


def test_action_projection():
    """Test action projection function."""
    print("Testing action projection...")
    
    # Test valid actions
    valid_actions = [
        "<think>Select facility 1</think><action>facility_1</action>",
        "<think>Choose facility 2</think><action>select_2</action>",
        "<think>Pick facility 3</think><action>3</action>"
    ]
    
    processed, valids = mclp_projection(valid_actions)
    assert len(processed) == 3, "Should process all actions"
    assert all(v == 1 for v in valids), "All actions should be valid"
    
    # Test invalid actions
    invalid_actions = [
        "<action>invalid</action>",  # No reasoning tag
        "<think>Reasoning</think><action>facility_abc</action>",  # Invalid facility ID
        "no tags at all"
    ]
    
    processed, valids = mclp_projection(invalid_actions)
    assert all(v == 0 for v in valids), "All actions should be invalid"
    
    print("✓ Action projection test passed")


def test_coverage_calculation():
    """Test coverage calculation logic."""
    print("Testing coverage calculation...")
    
    # Create simple test case
    demand_points = [(0, 0, 10), (5, 5, 20), (10, 10, 30)]
    facility_candidates = [(0, 0, 5), (6, 6, 8), (15, 15, 10)]
    coverage_matrix = np.array([
        [True, False, False],   # Demand 0 covered by facility 0
        [False, True, False],   # Demand 1 covered by facility 1
        [False, False, False]   # Demand 2 not covered by any facility
    ])
    
    env = MCLPEnvironment(
        demand_points=demand_points,
        facility_candidates=facility_candidates,
        coverage_matrix=coverage_matrix,
        budget=20.0,
        coverage_radius=10.0
    )
    
    env.reset()
    
    # Test incremental coverage calculation
    n_covered, covered_demand = env._get_incremental_coverage(0)
    assert n_covered == 1, "Facility 0 should cover 1 demand point"
    assert covered_demand == 10, "Covered demand should be 10"
    
    n_covered, covered_demand = env._get_incremental_coverage(1)
    assert n_covered == 1, "Facility 1 should cover 1 demand point"
    assert covered_demand == 20, "Covered demand should be 20"
    
    n_covered, covered_demand = env._get_incremental_coverage(2)
    assert n_covered == 0, "Facility 2 should cover 0 demand points"
    assert covered_demand == 0, "Covered demand should be 0"
    
    print("✓ Coverage calculation test passed")


def test_budget_constraints():
    """Test budget constraint enforcement."""
    print("Testing budget constraints...")
    
    # Create test case with expensive facilities
    demand_points = [(0, 0, 10), (5, 5, 20)]
    facility_candidates = [(0, 0, 5), (5, 5, 8), (10, 10, 15)]  # Last facility exceeds budget
    coverage_matrix = np.array([
        [True, False, False],
        [False, True, False]
    ])
    
    env = MCLPEnvironment(
        demand_points=demand_points,
        facility_candidates=facility_candidates,
        coverage_matrix=coverage_matrix,
        budget=10.0,  # Can only afford first two facilities
        coverage_radius=10.0
    )
    
    env.reset()
    
    # Test available facilities (should exclude expensive one)
    available = env._get_available_facilities()
    assert 2 not in available, "Expensive facility should not be available"
    assert len(available) == 2, "Should have 2 available facilities"
    
    # Test termination when budget exhausted
    env.step("facility_0")  # Cost: 5, remaining: 5
    env.step("facility_1")  # Cost: 8, remaining: -3
    
    available = env._get_available_facilities()
    assert len(available) == 0, "Should have no available facilities after budget exhausted"
    
    print("✓ Budget constraints test passed")


def run_all_tests():
    """Run all tests."""
    print("Running MCLP environment tests...\n")
    
    try:
        test_instance_generation()
        test_core_environment()
        test_llm_wrapper()
        test_action_projection()
        test_coverage_calculation()
        test_budget_constraints()
        
        print("\n🎉 All tests passed!")
        return True
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
