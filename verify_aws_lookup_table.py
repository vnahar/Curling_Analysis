#!/usr/bin/env python3
"""
Verify AWS lookup table contains correct pre-computed predictions.

This script validates that the end_model_202510.json file has accurate
predictions by comparing lookup values against on-the-fly computation.
"""

import json
import math
import random
from pathlib import Path
import sys


def load_model_from_json(json_path: str) -> dict:
    """Load Poisson regression model from JSON file."""
    with open(json_path, 'r') as f:
        return json.load(f)


def load_lookup_table(json_path: str) -> dict:
    """Load the pre-computed lookup table."""
    print(f"📦 Loading lookup table from {json_path}...")
    with open(json_path, 'r') as f:
        lookup = json.load(f)
    print(f"✅ Loaded {len(lookup):,} scenarios")
    return lookup


def poisson_pmf(k: int, lambda_val: float) -> float:
    """Calculate Poisson probability mass function."""
    if lambda_val < 0:
        raise ValueError("Lambda must be non-negative")
    if k < 0:
        return 0.0
    return (lambda_val ** k * math.exp(-lambda_val)) / math.factorial(k)


def predict_end_probabilities(model_json: dict, has_hammer: int, score_diff: int,
                               end_num: int, elo_diff: float) -> tuple:
    """Generate probability distribution using the model."""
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
        probs[str(k)] = poisson_pmf(k, lambda_val)
    probs['5+'] = 1 - sum(probs.values())

    return lambda_val, probs


def verify_scenario(state_key: str, lookup_value: list, model_json: dict) -> dict:
    """
    Verify a single scenario by comparing lookup value to computed value.

    Args:
        state_key: Key like "5_-2_100"
        lookup_value: [probs1, probs2, [expected1, expected2]]
        model_json: Model coefficients

    Returns:
        Dictionary with verification results
    """
    # Parse state key
    parts = state_key.split('_')
    end_num = int(parts[0])
    score_diff = int(parts[1])
    elo_diff = int(parts[2])

    # Extract lookup values
    probs1_lookup, probs2_lookup, expected_lookup = lookup_value

    # Compute values on-the-fly
    expected1_computed, probs1_computed = predict_end_probabilities(
        model_json, has_hammer=1, score_diff=score_diff,
        end_num=end_num, elo_diff=elo_diff
    )

    expected2_computed, probs2_computed = predict_end_probabilities(
        model_json, has_hammer=1, score_diff=-score_diff,
        end_num=end_num, elo_diff=-elo_diff
    )

    # Compare expected values
    expected1_diff = abs(expected_lookup[0] - expected1_computed)
    expected2_diff = abs(expected_lookup[1] - expected2_computed)

    # Compare probabilities
    max_prob1_diff = max(
        abs(probs1_lookup[k] - probs1_computed[k])
        for k in probs1_lookup.keys()
    )
    max_prob2_diff = max(
        abs(probs2_lookup[k] - probs2_computed[k])
        for k in probs2_lookup.keys()
    )

    return {
        'state_key': state_key,
        'end_num': end_num,
        'score_diff': score_diff,
        'elo_diff': elo_diff,
        'expected1_diff': expected1_diff,
        'expected2_diff': expected2_diff,
        'max_prob1_diff': max_prob1_diff,
        'max_prob2_diff': max_prob2_diff,
        'passed': (expected1_diff < 1e-10 and expected2_diff < 1e-10 and
                   max_prob1_diff < 1e-10 and max_prob2_diff < 1e-10)
    }


def main():
    """Main verification function."""
    print("\n" + "="*70)
    print("AWS LOOKUP TABLE VERIFICATION")
    print("="*70)

    # Paths
    model_path = "models/poisson_model_10_17_25.json"
    lookup_path = "models/end_model_202510.json"

    # Check files exist
    if not Path(model_path).exists():
        print(f"\n❌ Error: Model not found at {model_path}")
        sys.exit(1)

    if not Path(lookup_path).exists():
        print(f"\n❌ Error: Lookup table not found at {lookup_path}")
        print("   Please run generate_aws_lookup_table.py first")
        sys.exit(1)

    # Load files
    print(f"\n📦 Loading model from {model_path}...")
    model_json = load_model_from_json(model_path)
    print("✅ Model loaded")

    print()
    lookup_table = load_lookup_table(lookup_path)

    # File statistics
    file_size = Path(lookup_path).stat().st_size
    file_size_mb = file_size / (1024 * 1024)
    print(f"\n📊 Lookup table statistics:")
    print(f"   Total scenarios: {len(lookup_table):,}")
    print(f"   File size: {file_size_mb:.2f} MB ({file_size:,} bytes)")

    # Test 1: Verify specific edge cases
    print("\n" + "="*70)
    print("TEST 1: Edge Case Verification")
    print("="*70)

    edge_cases = [
        ("1_0_0", "Start of game, tied, neutral ELO"),
        ("1_0_-300", "Start of game, tied, weak team"),
        ("1_0_300", "Start of game, tied, strong team"),
        ("10_-15_0", "End 10, down 15, neutral ELO"),
        ("10_15_0", "End 10, up 15, neutral ELO"),
        ("5_0_0", "Mid game, tied, neutral ELO"),
    ]

    print("\nTesting edge cases...")
    edge_results = []
    for state_key, description in edge_cases:
        if state_key in lookup_table:
            result = verify_scenario(state_key, lookup_table[state_key], model_json)
            edge_results.append(result)
            status = "✅ PASS" if result['passed'] else "❌ FAIL"
            print(f"  {status} | {state_key:15} | {description}")
            if not result['passed']:
                print(f"       Expected diff: {result['expected1_diff']:.2e}, {result['expected2_diff']:.2e}")
                print(f"       Prob diff: {result['max_prob1_diff']:.2e}, {result['max_prob2_diff']:.2e}")
        else:
            print(f"  ⚠️  SKIP | {state_key:15} | {description} (not in lookup)")

    # Test 2: Random sample verification
    print("\n" + "="*70)
    print("TEST 2: Random Sample Verification")
    print("="*70)

    n_samples = min(100, len(lookup_table))
    print(f"\nTesting {n_samples} random scenarios...")

    sample_keys = random.sample(list(lookup_table.keys()), n_samples)
    sample_results = []

    for state_key in sample_keys:
        result = verify_scenario(state_key, lookup_table[state_key], model_json)
        sample_results.append(result)

    # Analyze results
    passed = sum(1 for r in sample_results if r['passed'])
    failed = n_samples - passed

    print(f"\nResults:")
    print(f"  ✅ Passed: {passed}/{n_samples} ({passed/n_samples*100:.1f}%)")
    print(f"  ❌ Failed: {failed}/{n_samples}")

    if failed > 0:
        print("\nFailed scenarios:")
        for r in sample_results:
            if not r['passed']:
                print(f"  {r['state_key']}: expected_diff={r['expected1_diff']:.2e}, prob_diff={r['max_prob1_diff']:.2e}")

    # Test 3: Coverage verification
    print("\n" + "="*70)
    print("TEST 3: Coverage Verification")
    print("="*70)

    print("\nChecking grid coverage...")

    # Count scenarios by end
    end_counts = {}
    for key in lookup_table.keys():
        end_num = int(key.split('_')[0])
        end_counts[end_num] = end_counts.get(end_num, 0) + 1

    print("\nScenarios per end:")
    for end_num in sorted(end_counts.keys()):
        print(f"  End {end_num:2d}: {end_counts[end_num]:,} scenarios")

    # Test 4: Structure validation
    print("\n" + "="*70)
    print("TEST 4: Structure Validation")
    print("="*70)

    print("\nValidating JSON structure...")
    structure_valid = True

    sample_key = list(lookup_table.keys())[0]
    sample_value = lookup_table[sample_key]

    if not isinstance(sample_value, list):
        print("❌ Value is not a list")
        structure_valid = False
    elif len(sample_value) != 3:
        print(f"❌ Value has {len(sample_value)} elements, expected 3")
        structure_valid = False
    else:
        probs1, probs2, expected = sample_value

        # Check probs1
        if not isinstance(probs1, dict):
            print("❌ probs1 is not a dict")
            structure_valid = False
        elif set(probs1.keys()) != {'0', '1', '2', '3', '4', '5+'}:
            print(f"❌ probs1 has wrong keys: {probs1.keys()}")
            structure_valid = False

        # Check probs2
        if not isinstance(probs2, dict):
            print("❌ probs2 is not a dict")
            structure_valid = False
        elif set(probs2.keys()) != {'0', '1', '2', '3', '4', '5+'}:
            print(f"❌ probs2 has wrong keys: {probs2.keys()}")
            structure_valid = False

        # Check expected
        if not isinstance(expected, list):
            print("❌ expected is not a list")
            structure_valid = False
        elif len(expected) != 2:
            print(f"❌ expected has {len(expected)} elements, expected 2")
            structure_valid = False

    if structure_valid:
        print("✅ JSON structure is valid")
        print(f"\nSample entry ({sample_key}):")
        print(f"  probs1 keys: {list(probs1.keys())}")
        print(f"  probs2 keys: {list(probs2.keys())}")
        print(f"  expected: {expected}")

    # Final summary
    print("\n" + "="*70)
    print("VERIFICATION SUMMARY")
    print("="*70)

    all_tests_passed = (
        all(r['passed'] for r in edge_results) and
        failed == 0 and
        structure_valid
    )

    if all_tests_passed:
        print("\n✅ ALL TESTS PASSED!")
        print("\nThe lookup table is verified and ready for AWS deployment.")
        print(f"\nFile: {lookup_path}")
        print(f"Size: {file_size_mb:.2f} MB")
        print(f"Scenarios: {len(lookup_table):,}")
    else:
        print("\n❌ VERIFICATION FAILED!")
        print("\nPlease review the errors above and regenerate the lookup table.")
        sys.exit(1)

    print("="*70)


if __name__ == "__main__":
    main()
