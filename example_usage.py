"""Example usage of the Curling Analytics Suite."""

from curling_analytics import CurlingAnalytics, GameState

def main():
    print("🥌 CURLING ANALYTICS EXAMPLE")
    print("=" * 40)

    # Initialize analytics (assumes data exists)
    analytics = CurlingAnalytics()

    # Quick prediction without full pipeline
    try:
        predictor = analytics.setup_prediction()
        simulator = analytics.setup_simulation()

        # Example 1: Critical end 8 scenario
        print("\n🎯 SCENARIO: End 8, Team down by 1 with hammer")
        state = GameState(has_hammer=1, score_difference=-1, end_number=8, elo_difference=0)
        expected, probs = predictor.predict_probabilities(state)
        print(f"Expected points: {expected:.3f}")
        print(f"P(0 points): {probs['0']:.1%}")
        print(f"P(1 point): {probs['1']:.1%}")
        print(f"P(2+ points): {sum(float(probs[k]) for k in ['2', '3', '4', '5+']):.1%}")

        # Example 2: Complete end simulation
        print(f"\n🎲 SIMULATION: Complete end outcomes")
        team_a = GameState(has_hammer=1, score_difference=-1, end_number=8, elo_difference=0)
        team_b = GameState(has_hammer=0, score_difference=1, end_number=8, elo_difference=0)
        result = simulator.simulate_end(team_a, team_b, "Team_A")

        print(f"Top 3 outcomes:")
        for i, outcome in enumerate(result.outcomes[:3], 1):
            print(f"  {i}. {outcome.scenario_description}: {outcome.probability:.1%}")

        print(f"\n📊 SUMMARY:")
        print(f"Team A scoring probability: {result.summary_stats['team_a_scoring_probability']:.1%}")
        print(f"Team B scoring probability: {result.summary_stats['team_b_scoring_probability']:.1%}")
        print(f"Blank end probability: {result.summary_stats['blank_probability']:.1%}")

    except FileNotFoundError:
        print("❌ Model not found. Run full pipeline first:")
        print("analytics.run_complete_pipeline()")

if __name__ == "__main__":
    main()