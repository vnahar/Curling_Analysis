"""Show detailed probability calculations for end scoring."""

import warnings
warnings.filterwarnings('ignore')

import math
from scipy.stats import poisson
from curling_analytics import CurlingEndPredictor, GameState

def show_probability_breakdown(end_number, score_difference, has_hammer, elo_difference):
    """Show complete probability breakdown with calculations."""

    print("🎲 COMPLETE PROBABILITY BREAKDOWN")
    print("=" * 60)

    # Input parameters
    print(f"Input: End {end_number}, Score Diff {score_difference}, Hammer {has_hammer}, ELO {elo_difference}")
    print()

    # Get prediction
    predictor = CurlingEndPredictor()
    state = GameState(
        has_hammer=has_hammer,
        score_difference=score_difference,
        end_number=end_number,
        elo_difference=elo_difference
    )

    expected_lambda = predictor.predict_expected_score(state)
    print(f"🎯 Expected λ (lambda): {expected_lambda:.6f}")
    print()

    # Calculate individual probabilities using Poisson formula
    print("📊 PROBABILITY CALCULATIONS:")
    print("-" * 40)
    print("Points | Formula                    | Probability")
    print("-" * 50)

    probabilities = {}
    cumulative = 0

    for points in range(8):  # 0 through 7 points
        if points <= 6:
            # Regular Poisson PMF: P(k) = (λ^k * e^(-λ)) / k!
            prob = poisson.pmf(points, expected_lambda)
            formula = f"λ^{points} × e^(-λ) / {points}!"
        else:
            # For 7+ points, use survival function: P(X ≥ 7) = 1 - P(X ≤ 6)
            prob = 1 - poisson.cdf(6, expected_lambda)
            formula = "1 - P(X ≤ 6)"

        probabilities[points] = prob
        cumulative += prob

        if points <= 6:
            print(f"  {points}    | {formula:<25} | {prob:.4f} = {prob*100:.1f}%")
        else:
            print(f" {points}+   | {formula:<25} | {prob:.4f} = {prob*100:.1f}%")

        if points >= 6:  # Stop after 7+ calculation
            break

    print("-" * 50)
    print(f"Total probability: {cumulative:.4f} = {cumulative*100:.1f}%")
    print()

    # Show step-by-step calculation for P(0) and P(1)
    print("🧮 DETAILED CALCULATIONS:")
    print("-" * 40)

    # P(0) calculation
    p0_detailed = math.exp(-expected_lambda)
    print(f"P(0) = e^(-λ) = e^(-{expected_lambda:.6f}) = {p0_detailed:.6f} = {p0_detailed*100:.1f}%")

    # P(1) calculation
    p1_detailed = expected_lambda * math.exp(-expected_lambda)
    print(f"P(1) = λ × e^(-λ) = {expected_lambda:.6f} × {math.exp(-expected_lambda):.6f} = {p1_detailed:.6f} = {p1_detailed*100:.1f}%")

    # P(2) calculation
    p2_detailed = (expected_lambda**2 / 2) * math.exp(-expected_lambda)
    print(f"P(2) = λ² × e^(-λ) / 2! = {expected_lambda:.6f}² × {math.exp(-expected_lambda):.6f} / 2 = {p2_detailed:.6f} = {p2_detailed*100:.1f}%")

    print()

    # Verification with scipy
    print("✅ VERIFICATION WITH SCIPY:")
    print("-" * 40)
    for points in range(5):
        scipy_prob = poisson.pmf(points, expected_lambda)
        manual_prob = probabilities[points]
        match = "✅" if abs(scipy_prob - manual_prob) < 0.0001 else "❌"
        print(f"P({points}): Manual={manual_prob:.4f}, SciPy={scipy_prob:.4f} {match}")

    print()

    # Show practical interpretation
    print("🎯 PRACTICAL INTERPRETATION:")
    print("-" * 40)

    # Sort probabilities by likelihood
    prob_list = [(points, prob) for points, prob in probabilities.items() if points < 7]
    prob_list.sort(key=lambda x: x[1], reverse=True)

    print("Most likely outcomes (in order):")
    for i, (points, prob) in enumerate(prob_list[:5], 1):
        print(f"  {i}. Score {points} points: {prob*100:.1f}% chance")

    print()

    # Strategic implications
    print("⚡ STRATEGIC IMPLICATIONS:")
    print("-" * 40)

    blank_prob = probabilities[0]
    scoring_prob = 1 - blank_prob

    if blank_prob > 0.7:
        strategy = "Very defensive situation - expect blank end"
    elif blank_prob > 0.5:
        strategy = "Somewhat defensive - blank end likely"
    else:
        strategy = "Good scoring opportunity"

    print(f"Blank end probability: {blank_prob*100:.1f}%")
    print(f"Any scoring probability: {scoring_prob*100:.1f}%")
    print(f"Strategy recommendation: {strategy}")

    if probabilities[1] > 0.15:  # >15% chance of 1 point
        print(f"Single point very possible ({probabilities[1]*100:.1f}% chance)")

    if sum(probabilities[i] for i in range(2, 7)) > 0.05:  # >5% chance of 2+
        multi_prob = sum(probabilities[i] for i in range(2, 7)) * 100
        print(f"Multiple points possible ({multi_prob:.1f}% chance for 2+)")

def main():
    # Example from user's question
    show_probability_breakdown(8, -1, 1, 100)

    print("\n" + "="*60)
    print("Compare with different scenario:")
    print("="*60)

    # Compare with early game scenario
    show_probability_breakdown(3, 0, 1, 0)

if __name__ == "__main__":
    main()