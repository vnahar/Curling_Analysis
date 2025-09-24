"""Investigate ELO impact in the curling model."""

import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import pickle
from curling_analytics import CurlingEndPredictor, GameState

def check_model_coefficients():
    """Check the actual model coefficients."""
    print("🔍 MODEL COEFFICIENTS ANALYSIS")
    print("=" * 50)

    with open('output/poisson_scoring_model.pkl', 'rb') as f:
        model_data = pickle.load(f)
        model = model_data['model']
        features = model_data['features']

    print("Feature coefficients:")
    for feature, coef in zip(features, model.coef_):
        print(f"  {feature}: {coef:.6f}")
    print(f"  Intercept: {model.intercept_:.6f}")

    return dict(zip(features, model.coef_))

def check_elo_distribution():
    """Check ELO_Difference distribution in training data."""
    print("\n📊 ELO_DIFFERENCE DISTRIBUTION IN TRAINING DATA")
    print("=" * 50)

    # Load the training data
    df = pd.read_csv('output/dataset_with_points.csv')

    print(f"ELO_Difference statistics:")
    print(f"  Count: {len(df)}")
    print(f"  Mean: {df['ELO_Difference'].mean():.3f}")
    print(f"  Std: {df['ELO_Difference'].std():.3f}")
    print(f"  Min: {df['ELO_Difference'].min():.3f}")
    print(f"  Max: {df['ELO_Difference'].max():.3f}")
    print(f"  Median: {df['ELO_Difference'].median():.3f}")

    # Check distribution
    print(f"\nELO_Difference distribution:")
    print(f"  [-200, -100): {len(df[(df['ELO_Difference'] >= -200) & (df['ELO_Difference'] < -100)])}")
    print(f"  [-100, -50):  {len(df[(df['ELO_Difference'] >= -100) & (df['ELO_Difference'] < -50)])}")
    print(f"  [-50, -10):   {len(df[(df['ELO_Difference'] >= -50) & (df['ELO_Difference'] < -10)])}")
    print(f"  [-10, 10]:    {len(df[(df['ELO_Difference'] >= -10) & (df['ELO_Difference'] <= 10)])}")
    print(f"  (10, 50]:     {len(df[(df['ELO_Difference'] > 10) & (df['ELO_Difference'] <= 50)])}")
    print(f"  (50, 100]:    {len(df[(df['ELO_Difference'] > 50) & (df['ELO_Difference'] <= 100)])}")
    print(f"  (100, 200]:   {len(df[(df['ELO_Difference'] > 100) & (df['ELO_Difference'] <= 200)])}")

    # Check correlation with Points_Scored
    correlation = df['ELO_Difference'].corr(df['Points_Scored'])
    print(f"\nCorrelation between ELO_Difference and Points_Scored: {correlation:.4f}")

    return df

def test_extreme_elo_scenarios():
    """Test extreme ELO scenarios to see model behavior."""
    print("\n🧪 EXTREME ELO SCENARIOS TEST")
    print("=" * 50)

    predictor = CurlingEndPredictor()

    # Base scenario: End 5, tied, with hammer
    base_scenario = {
        'end_number': 5,
        'score_difference': 0,
        'has_hammer': 1
    }

    elo_tests = [-200, -100, -50, 0, 50, 100, 200]

    print("ELO Impact Test (End 5, tied, with hammer):")
    print("ELO_Diff | Expected | P(0)   | P(1)   | P(2)   | Change")
    print("-" * 55)

    baseline_expected = None
    for elo_diff in elo_tests:
        state = GameState(
            has_hammer=base_scenario['has_hammer'],
            score_difference=base_scenario['score_difference'],
            end_number=base_scenario['end_number'],
            elo_difference=elo_diff
        )

        expected, probs = predictor.predict_probabilities(state)

        if baseline_expected is None:
            baseline_expected = expected
            change = 0.0
        else:
            change = expected - baseline_expected

        print(f"{elo_diff:8} | {expected:.3f}   | {float(probs['0']):.1%} | {float(probs['1']):.1%} | {float(probs['2']):.1%} | {change:+.3f}")

def analyze_feature_scaling():
    """Analyze if feature scaling is causing issues."""
    print("\n📏 FEATURE SCALING ANALYSIS")
    print("=" * 50)

    df = pd.read_csv('output/dataset_with_points.csv')

    print("Feature value ranges in training data:")
    for feature in ['Has_Hammer', 'Score_Difference', 'End_Number', 'ELO_Difference']:
        print(f"  {feature}:")
        print(f"    Range: [{df[feature].min():.1f}, {df[feature].max():.1f}]")
        print(f"    Std: {df[feature].std():.3f}")
        print(f"    Mean: {df[feature].mean():.3f}")

def main():
    """Run complete ELO investigation."""
    coefficients = check_model_coefficients()
    df = check_elo_distribution()
    test_extreme_elo_scenarios()
    analyze_feature_scaling()

    print("\n🎯 DIAGNOSIS")
    print("=" * 50)

    elo_coef = coefficients['ELO_Difference']
    print(f"ELO coefficient: {elo_coef:.6f}")

    if abs(elo_coef) < 0.001:
        print("❌ ELO coefficient is extremely small - almost no impact!")
        print("   This suggests:")
        print("   1. ELO differences in training data might be too small")
        print("   2. Feature scaling issues")
        print("   3. ELO signal is being overwhelmed by other features")
    else:
        print("✅ ELO coefficient seems reasonable")

if __name__ == "__main__":
    main()