#!/usr/bin/env python3
"""
Generate AWS-compatible lookup table with pre-computed predictions.

This script creates the end_model_202510.json file that contains pre-computed
predictions for all possible game states, matching the AWS architecture.
"""

import json
import math
from pathlib import Path
import sys


def load_model_from_json(json_path: str) -> dict:
    """Load Poisson regression model from JSON file."""
    with open(json_path, 'r') as f:
        return json.load(f)


def poisson_pmf(k: int, lambda_val: float) -> float:
    """
    Calculate Poisson probability mass function: P(X=k) for given lambda.

    Formula: P(k) = (lambda^k * e^(-lambda)) / k!
    """
    if lambda_val < 0:
        raise ValueError("Lambda must be non-negative")
    if k < 0:
        return 0.0

    return (lambda_val ** k * math.exp(-lambda_val)) / math.factorial(k)


def predict_end_probabilities(model_json: dict, has_hammer: int, score_diff: int,
                               end_num: int, elo_diff: float) -> tuple:
    """
    Generate probability distribution for an end using JSON model.

    Returns:
        Tuple of (expected_points, probability_dict)
    """
    # Scale ELO difference
    elo_scaled = elo_diff / model_json['elo_scaling_factor']

    # Calculate linear predictor
    coef = model_json['coefficients']
    intercept = model_json['intercept']

    linear_pred = (
        intercept +
        coef['Has_Hammer'] * has_hammer +
        coef['Score_Difference'] * score_diff +
        coef['End_Number'] * end_num +
        coef['ELO_Difference'] * elo_scaled
    )

    # Calculate lambda (expected value) using exp link function
    lambda_val = math.exp(linear_pred)

    # Calculate probabilities using Poisson PMF
    probs = {}
    for k in range(5):
        probs[str(k)] = poisson_pmf(k, lambda_val)
    probs['5+'] = 1 - sum(probs.values())

    return lambda_val, probs


def generate_lookup_table(model_json: dict) -> dict:
    """
    Generate pre-computed predictions for all game states.

    Game state grid:
        - Ends: 1 to 10
        - Score differences: -15 to +15
        - ELO differences: -300 to +300 (step=10)

    Returns:
        Dictionary mapping state_key -> [probs1, probs2, [expected1, expected2]]
    """
    print("\n" + "="*70)
    print("GENERATING AWS LOOKUP TABLE")
    print("="*70)

    # Define the grid
    ends = range(1, 11)              # 10 ends
    diffs = range(-15, 16)           # 31 score differences
    elos = range(-300, 301, 10)      # 61 ELO values

    total_scenarios = len(list(ends)) * len(list(diffs)) * len(list(elos))
    print(f"\nGrid dimensions:")
    print(f"  Ends: {len(list(ends))} (1-10)")
    print(f"  Score differences: {len(list(diffs))} (-15 to +15)")
    print(f"  ELO differences: {len(list(elos))} (-300 to +300, step=10)")
    print(f"  Total scenarios: {total_scenarios:,}")

    state_dict = {}
    count = 0

    print("\nGenerating predictions...")

    for end_num in ends:
        for diff in diffs:
            # Skip invalid states (can't have score diff at start of game)
            if end_num == 1 and diff != 0:
                continue

            for elo in elos:
                # Create state key: "end_diff_elo"
                state_key = f'{end_num}_{diff}_{elo}'

                # Predict for team with hammer (hammer=1)
                expected1, probs1 = predict_end_probabilities(
                    model_json,
                    has_hammer=1,
                    score_diff=diff,
                    end_num=end_num,
                    elo_diff=elo
                )

                # Predict for team without hammer (hammer=0)
                # Note: flip score_diff and elo_diff for opponent perspective
                expected2, probs2 = predict_end_probabilities(
                    model_json,
                    has_hammer=1,  # We always predict for hammer team
                    score_diff=-diff,  # Opponent's perspective
                    end_num=end_num,
                    elo_diff=-elo  # Opponent's ELO advantage
                )

                # Store in AWS format: [probs1, probs2, [expected1, expected2]]
                state_dict[state_key] = [probs1, probs2, [expected1, expected2]]

                count += 1
                if count % 1000 == 0:
                    print(f"  Generated {count:,} / {total_scenarios:,} scenarios...")

    print(f"\n✅ Generated {len(state_dict):,} scenarios")

    return state_dict


def save_lookup_table(state_dict: dict, output_path: str) -> None:
    """Save the lookup table to JSON file."""
    print(f"\n💾 Saving to {output_path}...")

    # Convert to JSON string
    json_str = json.dumps(state_dict, indent=2)

    # Calculate file size
    size_bytes = len(json_str.encode('utf-8'))
    size_kb = size_bytes / 1024
    size_mb = size_kb / 1024

    # Save to file
    with open(output_path, 'w') as f:
        f.write(json_str)

    print(f"✅ Saved lookup table:")
    print(f"   File size: {size_mb:.2f} MB ({size_kb:.1f} KB, {size_bytes:,} bytes)")
    print(f"   Scenarios: {len(state_dict):,}")
    print(f"   Path: {output_path}")


def main():
    """Main execution function."""
    print("\n" + "="*70)
    print("AWS LOOKUP TABLE GENERATOR")
    print("="*70)

    # Paths
    model_path = "models/poisson_model_10_17_25.json"
    output_path = "models/end_model_202510.json"

    # Check if model exists
    if not Path(model_path).exists():
        print(f"\n❌ Error: Model not found at {model_path}")
        print("   Please run extract_model_to_json.py first")
        sys.exit(1)

    # Load the verified model
    print(f"\n📦 Loading model from {model_path}...")
    model_json = load_model_from_json(model_path)
    print("✅ Model loaded")
    print(f"   Intercept: {model_json['intercept']:.6f}")
    print(f"   Coefficients: {list(model_json['coefficients'].keys())}")

    # Generate lookup table
    state_dict = generate_lookup_table(model_json)

    # Save to file
    save_lookup_table(state_dict, output_path)

    # Show sample entries
    print("\n📊 Sample entries:")
    sample_keys = list(state_dict.keys())[:3]
    for key in sample_keys:
        probs1, probs2, expected = state_dict[key]
        print(f"\n  {key}:")
        print(f"    Expected (hammer/no-hammer): {expected[0]:.4f} / {expected[1]:.4f}")
        print(f"    P(0|hammer): {probs1['0']:.4f}, P(1|hammer): {probs1['1']:.4f}, P(2|hammer): {probs1['2']:.4f}")

    print("\n" + "="*70)
    print("✅ LOOKUP TABLE GENERATION COMPLETE!")
    print("="*70)
    print(f"\nNext steps:")
    print(f"  1. Run verification: python verify_aws_lookup_table.py")
    print(f"  2. Upload to S3: aws s3 cp {output_path} s3://your-bucket/curling/processed/artifacts/")
    print()


if __name__ == "__main__":
    main()
