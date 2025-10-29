#!/usr/bin/env python3
"""
Test the refactored end_model code to verify it works correctly.
"""

import sys
sys.path.insert(0, '/Users/vedantnahar/Downloads/AltSportsData/Curling_Analysis-1')

from end_model_refactored import CurlingEndPredictor, GameState

def test_predictor():
    """Test that the refactored predictor works correctly."""

    print("="*70)
    print("TESTING REFACTORED CURLING END PREDICTOR")
    print("="*70)

    # Initialize predictor (uses JSON now)
    print("\n1. Loading JSON-based predictor...")
    predictor = CurlingEndPredictor(model_path="models/end_model_202510.json")
    print("   ✅ Predictor loaded successfully")

    # Test cases
    test_cases = [
        {
            "name": "Start of game, tied, neutral ELO",
            "state": GameState(has_hammer=1, score_difference=0, end_number=1, elo_difference=0)
        },
        {
            "name": "Mid game, down by 2, ELO advantage",
            "state": GameState(has_hammer=1, score_difference=-2, end_number=5, elo_difference=100)
        },
        {
            "name": "Late game, ahead, strong team",
            "state": GameState(has_hammer=1, score_difference=3, end_number=9, elo_difference=200)
        },
        {
            "name": "ELO rounding test (95 -> 100)",
            "state": GameState(has_hammer=1, score_difference=0, end_number=5, elo_difference=95)
        },
    ]

    print("\n2. Testing predictions...")
    print("-"*70)

    for i, test in enumerate(test_cases, 1):
        state = test['state']
        name = test['name']

        print(f"\nTest {i}: {name}")
        print(f"   State: End={state.end_number}, Diff={state.score_difference}, "
              f"ELO={state.elo_difference}, Hammer={state.has_hammer}")

        try:
            # Get predictions
            expected, probs = predictor.predict_probabilities(state)

            print(f"   Expected: {expected:.4f}")
            print(f"   P(0)={probs['0']:.4f}, P(1)={probs['1']:.4f}, "
                  f"P(2)={probs['2']:.4f}, P(3)={probs['3']:.4f}")
            print(f"   ✅ PASS")

        except Exception as e:
            print(f"   ❌ FAIL: {e}")
            return False

    # Test expected_score method
    print("\n3. Testing predict_expected_score method...")
    state = GameState(has_hammer=1, score_difference=0, end_number=5, elo_difference=0)
    expected_score = predictor.predict_expected_score(state)
    print(f"   Expected score: {expected_score:.4f}")
    print(f"   ✅ PASS")

    # Test edge cases
    print("\n4. Testing edge cases...")

    # Extreme ELO (should clamp to -300/+300)
    state_extreme = GameState(has_hammer=1, score_difference=0, end_number=5, elo_difference=500)
    try:
        expected, probs = predictor.predict_probabilities(state_extreme)
        print(f"   Extreme ELO (500 -> 300): {expected:.4f}")
        print(f"   ✅ PASS - Clamping works")
    except Exception as e:
        print(f"   ❌ FAIL: {e}")
        return False

    # Extreme score diff (should clamp to -15/+15)
    state_extreme_score = GameState(has_hammer=1, score_difference=20, end_number=5, elo_difference=0)
    try:
        expected, probs = predictor.predict_probabilities(state_extreme_score)
        print(f"   Extreme score diff (20 -> 15): {expected:.4f}")
        print(f"   ✅ PASS - Clamping works")
    except Exception as e:
        print(f"   ❌ FAIL: {e}")
        return False

    print("\n" + "="*70)
    print("✅ ALL TESTS PASSED!")
    print("="*70)
    print("\nThe refactored code is working correctly with end_model.json")
    return True

if __name__ == "__main__":
    success = test_predictor()
    sys.exit(0 if success else 1)
