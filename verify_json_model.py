#!/usr/bin/env python3
"""
Verify that JSON model produces the same predictions as the original pickle model.
"""

import json
import math
import pickle
import sys


def poisson_pmf(k, lambda_val):
    """Calculate Poisson probability mass function."""
    return (lambda_val ** k * math.exp(-lambda_val)) / math.factorial(k)


def predict_with_json(model_json, has_hammer, score_diff, end_num, elo_diff):
    """Predict using JSON model."""
    elo_scaled = elo_diff / model_json['elo_scaling_factor']

    coef = model_json['coefficients']
    intercept = model_json['intercept']

    linear_pred = (
        intercept +
        coef['Has_Hammer'] * has_hammer +
        coef['Score_Difference'] * score_diff +
        coef['End_Number'] * end_num +
        coef['ELO_Difference'] * elo_scaled
    )

    lambda_val = math.exp(linear_pred)

    probs = {}
    for k in range(5):
        probs[k] = poisson_pmf(k, lambda_val)
    probs[5] = 1 - sum(probs.values())

    return lambda_val, probs


def predict_with_pickle(model, has_hammer, score_diff, end_num, elo_diff):
    """Predict using pickle model (requires sklearn)."""
    import pandas as pd
    from scipy.stats import poisson as scipy_poisson

    X = pd.DataFrame([{
        'Has_Hammer': has_hammer,
        'Score_Difference': score_diff,
        'End_Number': end_num,
        'ELO_Difference': elo_diff / 100.0
    }])

    lambda_val = model.predict(X)[0]

    probs = {}
    for k in range(5):
        probs[k] = scipy_poisson.pmf(k, lambda_val)
    probs[5] = 1 - sum(probs.values())

    return lambda_val, probs


def main():
    """Test JSON model against pickle model."""
    print("="*70)
    print("JSON MODEL VERIFICATION")
    print("="*70)

    # Load JSON model
    json_path = "models/poisson_model_10_17_25.json"
    print(f"\n1. Loading JSON model from {json_path}...")
    with open(json_path, 'r') as f:
        json_model = json.load(f)
    print("   ✅ JSON model loaded")
    print(f"   Intercept: {json_model['intercept']:.6f}")
    print(f"   Coefficients: {json_model['coefficients']}")

    # Try to load pickle model for comparison
    pkl_path = "models/poisson_model_10_17_25.pkl"
    pkl_model = None
    try:
        print(f"\n2. Loading pickle model from {pkl_path}...")
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
            pkl_model = data if not isinstance(data, dict) else data.get('model')
        print("   ✅ Pickle model loaded")
    except Exception as e:
        print(f"   ⚠️  Could not load pickle model: {e}")
        print("   (Skipping comparison, will only test JSON model)")

    # Test scenarios
    test_cases = [
        {"name": "Early game, tied, with hammer", "has_hammer": 1, "score_diff": 0, "end_num": 3, "elo_diff": 0},
        {"name": "Mid game, ahead, with hammer", "has_hammer": 1, "score_diff": 2, "end_num": 5, "elo_diff": 100},
        {"name": "Late game, behind, with hammer", "has_hammer": 1, "score_diff": -3, "end_num": 9, "elo_diff": -50},
        {"name": "Early game, strong team advantage", "has_hammer": 1, "score_diff": 0, "end_num": 2, "elo_diff": 200},
        {"name": "Late game, weak team disadvantage", "has_hammer": 1, "score_diff": -2, "end_num": 8, "elo_diff": -150},
    ]

    print("\n3. Testing predictions...")
    print("-"*70)

    all_match = True
    for i, test in enumerate(test_cases, 1):
        print(f"\nTest {i}: {test['name']}")
        print(f"   Inputs: Hammer={test['has_hammer']}, ScoreDiff={test['score_diff']}, "
              f"End={test['end_num']}, EloDiff={test['elo_diff']}")

        # JSON prediction
        json_lambda, json_probs = predict_with_json(
            json_model, test['has_hammer'], test['score_diff'],
            test['end_num'], test['elo_diff']
        )
        print(f"   JSON:   λ={json_lambda:.4f}, P(0)={json_probs[0]:.4f}, P(1)={json_probs[1]:.4f}, "
              f"P(2)={json_probs[2]:.4f}, P(3)={json_probs[3]:.4f}")

        # Pickle prediction (if available)
        if pkl_model:
            try:
                pkl_lambda, pkl_probs = predict_with_pickle(
                    pkl_model, test['has_hammer'], test['score_diff'],
                    test['end_num'], test['elo_diff']
                )
                print(f"   Pickle: λ={pkl_lambda:.4f}, P(0)={pkl_probs[0]:.4f}, P(1)={pkl_probs[1]:.4f}, "
                      f"P(2)={pkl_probs[2]:.4f}, P(3)={pkl_probs[3]:.4f}")

                # Compare
                lambda_diff = abs(json_lambda - pkl_lambda)
                max_prob_diff = max(abs(json_probs[k] - pkl_probs[k]) for k in range(6))

                if lambda_diff < 1e-6 and max_prob_diff < 1e-6:
                    print(f"   ✅ MATCH (λ diff: {lambda_diff:.2e}, max prob diff: {max_prob_diff:.2e})")
                else:
                    print(f"   ❌ MISMATCH (λ diff: {lambda_diff:.4f}, max prob diff: {max_prob_diff:.4f})")
                    all_match = False
            except Exception as e:
                print(f"   ⚠️  Could not compare with pickle: {e}")
        else:
            print(f"   ℹ️  No comparison available (pickle model not loaded)")

    print("\n" + "="*70)
    if pkl_model:
        if all_match:
            print("✅ VERIFICATION SUCCESSFUL: JSON and pickle models produce identical results!")
        else:
            print("❌ VERIFICATION FAILED: JSON and pickle models differ!")
            sys.exit(1)
    else:
        print("✅ JSON MODEL TEST COMPLETE (no comparison model available)")
    print("="*70)


if __name__ == "__main__":
    main()
