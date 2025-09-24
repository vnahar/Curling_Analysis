"""Show detailed breakdown of P(2), P(3), P(4) probabilities."""

import warnings
warnings.filterwarnings('ignore')

from curling_analytics import CurlingEndSimulator, GameState

def analyze_specific_probabilities():
    """Analyze P(2), P(3), P(4) in detail."""

    print("🎯 DETAILED PROBABILITY BREAKDOWN: P(2), P(3), P(4)")
    print("=" * 70)
    print("End 8, Your team down 1, has hammer, +100 ELO advantage")
    print()

    simulator = CurlingEndSimulator()

    # Your team's state
    your_state = GameState(
        has_hammer=1, score_difference=-1, end_number=8, elo_difference=100
    )

    # Opponent's state
    opponent_state = GameState(
        has_hammer=0, score_difference=1, end_number=8, elo_difference=-100
    )

    # Run complete simulation
    result = simulator.simulate_end(your_state, opponent_state, "Your_Team")

    print("📊 EXTRACTING SPECIFIC PROBABILITIES:")
    print("-" * 50)

    # Extract P(2), P(3), P(4) scenarios
    scenarios = {
        'P(2)': [],
        'P(3)': [],
        'P(4)': []
    }

    for outcome in result.outcomes:
        if "Team A scores 2" in outcome.scenario_description:
            scenarios['P(2)'].append(outcome)
        elif "Team A scores 3" in outcome.scenario_description:
            scenarios['P(3)'].append(outcome)
        elif "Team A scores 4" in outcome.scenario_description:
            scenarios['P(4)'].append(outcome)

    # Analyze each probability
    for prob_type in ['P(2)', 'P(3)', 'P(4)']:
        points = prob_type[2]
        print(f"\n🎲 {prob_type} - YOUR TEAM SCORES {points} POINTS:")
        print("-" * 40)

        if scenarios[prob_type]:
            for outcome in scenarios[prob_type]:
                print(f"Scenario: {outcome.scenario_description}")
                print(f"Probability: {outcome.probability:.1%}")
                print(f"Next hammer: {outcome.next_hammer_team}")
                print(f"Game impact: You go from down 1 to {'up ' + str(int(points)-1) if int(points) > 1 else 'tied'}")
                print()

                # Strategic analysis
                if points == '2':
                    print("🎯 STRATEGIC IMPACT:")
                    print("• You take the lead (5-4)")
                    print("• Opponent gets hammer for End 9")
                    print("• Puts pressure on opponent to respond")
                    print("• Good position but opponent can tie with 1")

                elif points == '3':
                    print("🎯 STRATEGIC IMPACT:")
                    print("• You take commanding lead (6-4)")
                    print("• Opponent gets hammer for End 9")
                    print("• Opponent needs multiple good ends to catch up")
                    print("• Very strong position for you")

                elif points == '4':
                    print("🎯 STRATEGIC IMPACT:")
                    print("• You take dominant lead (7-4)")
                    print("• Opponent gets hammer for End 9")
                    print("• Opponent likely needs multiple ends to recover")
                    print("• Game-changing end")

        else:
            print(f"No scenarios found for {prob_type} (probability too low)")

    print("\n" + "="*70)
    print("📈 PROBABILITY MAGNITUDE ANALYSIS")
    print("="*70)

    # Compare probabilities
    p2_total = sum(o.probability for o in scenarios['P(2)'])
    p3_total = sum(o.probability for o in scenarios['P(3)'])
    p4_total = sum(o.probability for o in scenarios['P(4)'])

    print(f"P(2) total probability: {p2_total:.1%}")
    print(f"P(3) total probability: {p3_total:.1%}")
    print(f"P(4) total probability: {p4_total:.1%}")

    print("\n🔍 WHY THESE PROBABILITIES DECREASE:")
    print("-" * 50)
    print("P(2) > P(3) > P(4) because:")
    print("• Curling follows Poisson distribution")
    print("• Higher scores are exponentially less likely")
    print("• End 8 is defensive situation")
    print("• Being behind makes big scores harder")

    # Show mathematical relationship
    from curling_analytics import CurlingEndPredictor
    predictor = CurlingEndPredictor()
    expected = predictor.predict_expected_score(your_state)

    print(f"\nWith λ = {expected:.3f}:")
    print(f"• Each additional point becomes ~{expected:.1f}x less likely")
    print(f"• P(3) ≈ P(2) × λ/3 = {p2_total:.1%} × {expected:.3f}/3 ≈ {p2_total * expected/3:.1%}")
    print(f"• P(4) ≈ P(3) × λ/4 = {p3_total:.1%} × {expected:.3f}/4 ≈ {p3_total * expected/4:.1%}")

def compare_different_situations():
    """Compare P(2), P(3), P(4) in different game situations."""

    print("\n" + "="*70)
    print("🔄 COMPARISON: DIFFERENT GAME SITUATIONS")
    print("="*70)

    from curling_analytics import CurlingEndPredictor
    predictor = CurlingEndPredictor()

    situations = [
        ("End 3, tied, hammer", GameState(1, 0, 3, 0)),
        ("End 8, down 1, hammer", GameState(1, -1, 8, 0)),
        ("End 1, tied, hammer", GameState(1, 0, 1, 0))
    ]

    print("Situation                 | P(2)   | P(3)   | P(4)   | Expected")
    print("-" * 65)

    for desc, state in situations:
        expected, probs = predictor.predict_probabilities(state)
        p2 = float(probs['2'])
        p3 = float(probs['3'])
        p4 = float(probs['4'])

        print(f"{desc:<24} | {p2:.1%} | {p3:.1%} | {p4:.1%} | {expected:.3f}")

    print("\n🎯 KEY INSIGHTS:")
    print("• Early game (End 1,3) has much higher P(2), P(3), P(4)")
    print("• Late game (End 8) is more conservative")
    print("• Being behind reduces all scoring probabilities")
    print("• Hammer helps, but situation context dominates")

def main():
    analyze_specific_probabilities()
    compare_different_situations()

if __name__ == "__main__":
    main()