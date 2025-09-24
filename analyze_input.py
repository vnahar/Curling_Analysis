"""Analyze exactly how input parameters are processed in the model."""

import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import pickle
from curling_analytics import CurlingEndPredictor, GameState

def trace_input_processing():
    """Trace exactly how input gets processed through the system."""

    print("🔍 INPUT PARAMETER ANALYSIS")
    print("=" * 60)

    # Example input
    example_input = "python query.py 8 -1 1 100"
    print(f"Example command: {example_input}")
    print()

    # Parse the parameters
    end_number = 8
    score_difference = -1
    has_hammer = 1
    elo_difference = 100

    print("📊 PARAMETER BREAKDOWN:")
    print("-" * 30)
    print(f"End Number:       {end_number}")
    print(f"Score Difference: {score_difference}")
    print(f"Has Hammer:       {has_hammer}")
    print(f"ELO Difference:   {elo_difference}")
    print()

    # Create GameState object
    state = GameState(
        has_hammer=has_hammer,
        score_difference=score_difference,
        end_number=end_number,
        elo_difference=elo_difference
    )

    print("🏗️ GAMESTATE OBJECT:")
    print("-" * 30)
    print(f"state.has_hammer:        {state.has_hammer}")
    print(f"state.score_difference:  {state.score_difference}")
    print(f"state.end_number:        {state.end_number}")
    print(f"state.elo_difference:    {state.elo_difference}")
    print()

    # Show what gets fed to the model
    print("🤖 MODEL INPUT PREPARATION:")
    print("-" * 30)

    # This is what happens inside predict_expected_score()
    raw_input = {
        'Has_Hammer': state.has_hammer,
        'Score_Difference': state.score_difference,
        'End_Number': state.end_number,
        'ELO_Difference': state.elo_difference  # Original value
    }

    scaled_input = {
        'Has_Hammer': state.has_hammer,
        'Score_Difference': state.score_difference,
        'End_Number': state.end_number,
        'ELO_Difference': state.elo_difference / 100.0  # Scaled value
    }

    print("Raw input values:")
    for key, value in raw_input.items():
        print(f"  {key}: {value}")

    print("\nScaled input values (what model actually sees):")
    for key, value in scaled_input.items():
        print(f"  {key}: {value}")

    print()

    # Show model coefficients
    print("⚖️ MODEL COEFFICIENTS:")
    print("-" * 30)

    with open('output/poisson_scoring_model.pkl', 'rb') as f:
        model_data = pickle.load(f)
        coefficients = dict(zip(model_data['features'], model_data['model'].coef_))
        intercept = model_data['model'].intercept_

    for feature, coef in coefficients.items():
        print(f"  {feature}: {coef:.6f}")
    print(f"  Intercept: {intercept:.6f}")
    print()

    # Calculate the linear combination manually
    print("🧮 MANUAL CALCULATION:")
    print("-" * 30)

    linear_combination = intercept
    print(f"Start with intercept: {linear_combination:.6f}")

    for feature, coef in coefficients.items():
        value = scaled_input[feature]
        contribution = coef * value
        linear_combination += contribution
        print(f"  + ({feature} × {coef:.6f}) = {value} × {coef:.6f} = {contribution:.6f}")

    print(f"\nLinear combination: {linear_combination:.6f}")

    # Convert to expected value (exp for Poisson)
    import math
    expected_lambda = math.exp(linear_combination)
    print(f"Expected λ (e^{linear_combination:.6f}): {expected_lambda:.6f}")

    # Compare with actual prediction
    predictor = CurlingEndPredictor()
    actual_expected = predictor.predict_expected_score(state)
    print(f"Actual model prediction: {actual_expected:.6f}")
    print(f"Match: {'✅' if abs(expected_lambda - actual_expected) < 0.001 else '❌'}")
    print()

    # Analyze ELO impact specifically
    print("🎯 ELO IMPACT ANALYSIS:")
    print("-" * 30)

    elo_coefficient = coefficients['ELO_Difference']
    scaled_elo = elo_difference / 100.0
    elo_contribution = elo_coefficient * scaled_elo

    print(f"Original ELO difference: {elo_difference}")
    print(f"Scaled ELO difference: {scaled_elo}")
    print(f"ELO coefficient: {elo_coefficient:.6f}")
    print(f"ELO contribution to prediction: {elo_contribution:.6f}")
    print(f"ELO impact on final λ: {math.exp(elo_contribution):.6f}")

    # Show what different ELO values would do
    print("\n📈 ELO SCALING EXAMPLES:")
    print("-" * 30)

    elo_examples = [-200, -100, -50, 0, 50, 100, 200]

    print("ELO_Diff | Scaled | Contribution | λ_factor")
    print("-" * 45)

    for elo in elo_examples:
        scaled = elo / 100.0
        contribution = elo_coefficient * scaled
        lambda_factor = math.exp(contribution)
        print(f"{elo:8} | {scaled:6.2f} | {contribution:11.6f} | {lambda_factor:.6f}")

def main():
    trace_input_processing()

if __name__ == "__main__":
    main()