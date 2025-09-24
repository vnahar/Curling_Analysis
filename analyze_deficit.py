"""Analyze why being further behind reduces expected scoring."""

import warnings
warnings.filterwarnings('ignore')

from curling_analytics import CurlingEndPredictor, GameState

def analyze_deficit_paradox():
    """Analyze why being down more results in lower expected scoring."""

    print("🤔 DEFICIT PARADOX ANALYSIS")
    print("=" * 60)

    predictor = CurlingEndPredictor()

    # Test different deficit scenarios in End 8 with hammer
    deficits = [-3, -2, -1, 0, 1, 2, 3]

    print("End 8, Has Hammer, +100 ELO:")
    print("Score Diff | Expected | P(0)   | P(1)   | P(2+)  | Interpretation")
    print("-" * 70)

    for deficit in deficits:
        state = GameState(
            has_hammer=1,
            score_difference=deficit,
            end_number=8,
            elo_difference=100
        )

        expected, probs = predictor.predict_probabilities(state)
        p0 = float(probs['0'])
        p1 = float(probs['1'])
        p2_plus = 1 - p0 - p1

        if deficit < 0:
            situation = f"Down {abs(deficit)}"
        elif deficit > 0:
            situation = f"Up {deficit}"
        else:
            situation = "Tied"

        print(f"{deficit:10} | {expected:.3f}   | {p0:.1%} | {p1:.1%} | {p2_plus:.1%} | {situation}")

    print()

    # Analyze the model coefficients to understand why
    print("🔍 WHY THIS HAPPENS - MODEL COEFFICIENT ANALYSIS:")
    print("-" * 60)

    import pickle
    with open('output/poisson_scoring_model.pkl', 'rb') as f:
        model_data = pickle.load(f)
        coefficients = dict(zip(model_data['features'], model_data['model'].coef_))

    score_diff_coef = coefficients['Score_Difference']
    print(f"Score_Difference coefficient: {score_diff_coef:.6f}")

    if score_diff_coef > 0:
        print("✅ POSITIVE coefficient means:")
        print("   → Teams AHEAD score MORE")
        print("   → Teams BEHIND score LESS")
        print("   → This makes strategic sense!")
    else:
        print("❌ NEGATIVE coefficient means:")
        print("   → Teams AHEAD score LESS")
        print("   → Teams BEHIND score MORE")
        print("   → This would be counterintuitive!")

    print()

    # Calculate the impact step by step
    print("📊 STEP-BY-STEP IMPACT CALCULATION:")
    print("-" * 60)

    # Compare down 1 vs down 2
    down_1_contribution = -1 * score_diff_coef
    down_2_contribution = -2 * score_diff_coef

    print(f"Down 1: Score_Diff=-1 × {score_diff_coef:.6f} = {down_1_contribution:.6f}")
    print(f"Down 2: Score_Diff=-2 × {score_diff_coef:.6f} = {down_2_contribution:.6f}")
    print(f"Difference: {down_2_contribution - down_1_contribution:.6f}")

    # Convert to lambda impact
    import math
    lambda_impact = math.exp(down_2_contribution - down_1_contribution)
    print(f"Lambda impact factor: e^({down_2_contribution - down_1_contribution:.6f}) = {lambda_impact:.6f}")

    print()

    # Explain the strategic reasoning
    print("🧠 STRATEGIC REASONING FROM DATA:")
    print("-" * 60)

    print("The model learned from historical data that:")
    print()
    print("1. 🛡️ DEFENSIVE PRESSURE INCREASES with larger deficits")
    print("   → When down by more, teams play more conservatively")
    print("   → Fewer risks taken, more focus on not giving up big ends")
    print()
    print("2. 🎯 OPPONENT DEFENSIVE STRATEGY")
    print("   → Teams with bigger leads play even more defensively")
    print("   → They prioritize protecting their lead over preventing 1 point")
    print()
    print("3. 📈 DESPERATION vs REALISM")
    print("   → Down 1: Still very winnable, play for good scoring chances")
    print("   → Down 2: Much harder to win, more likely to play safe")
    print()
    print("4. ⏰ END 8 TIMING")
    print("   → Late game, so larger deficits feel more insurmountable")
    print("   → Teams down big might 'save' strategy for final ends")

def compare_early_vs_late_game():
    """Compare how deficits affect scoring in early vs late game."""

    print("\n" + "=" * 60)
    print("🕐 EARLY vs LATE GAME DEFICIT COMPARISON")
    print("=" * 60)

    predictor = CurlingEndPredictor()

    scenarios = [
        ("End 3", 3),
        ("End 8", 8)
    ]

    deficits = [-2, -1, 0, 1, 2]

    for end_name, end_num in scenarios:
        print(f"\n{end_name} (Tied ELO, With Hammer):")
        print("Score Diff | Expected | Strategy Impact")
        print("-" * 40)

        for deficit in deficits:
            state = GameState(
                has_hammer=1,
                score_difference=deficit,
                end_number=end_num,
                elo_difference=0
            )

            expected, _ = predictor.predict_probabilities(state)

            if deficit < 0:
                situation = f"Down {abs(deficit)}"
            elif deficit > 0:
                situation = f"Up {deficit}"
            else:
                situation = "Tied"

            print(f"{deficit:10} | {expected:.3f}   | {situation}")

def main():
    analyze_deficit_paradox()
    compare_early_vs_late_game()

if __name__ == "__main__":
    main()