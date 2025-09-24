"""Show complete end analysis including opponent scoring."""

import warnings
warnings.filterwarnings('ignore')

from curling_analytics import CurlingEndSimulator, GameState

def analyze_complete_end():
    """Show all possible end outcomes including opponent scoring."""

    print("🎯 COMPLETE END ANALYSIS")
    print("=" * 60)
    print("End 8, Your team down 1, has hammer, +100 ELO advantage")
    print()

    simulator = CurlingEndSimulator()

    # Your team's state
    your_state = GameState(
        has_hammer=1,           # You have hammer
        score_difference=-1,    # You're behind by 1
        end_number=8,
        elo_difference=100      # You're stronger
    )

    # Opponent's state
    opponent_state = GameState(
        has_hammer=0,           # Opponent doesn't have hammer
        score_difference=1,     # Opponent is ahead by 1
        end_number=8,
        elo_difference=-100     # Opponent is weaker
    )

    # Run complete simulation
    result = simulator.simulate_end(your_state, opponent_state, "Your_Team")

    print("🎲 ALL POSSIBLE END OUTCOMES:")
    print("-" * 60)
    print("Outcome                              | Probability | Next Hammer")
    print("-" * 60)

    for outcome in result.outcomes:
        print(f"{outcome.scenario_description:<35} | {outcome.probability:>8.1%} | {outcome.next_hammer_team}")

    print("-" * 60)
    print(f"Total probability: {sum(o.probability for o in result.outcomes):.1%}")

    print()
    print("📊 SUMMARY STATISTICS:")
    print("-" * 30)
    print(f"Your team scores something: {result.summary_stats['team_a_scoring_probability']:.1%}")
    print(f"Opponent scores something:  {result.summary_stats['team_b_scoring_probability']:.1%}")
    print(f"Blank end:                  {result.summary_stats['blank_probability']:.1%}")

    print()
    print("🎯 INTERPRETATION:")
    print("-" * 30)
    print("The P(0)=76.3% from single-team prediction means:")
    print("• Your team doesn't score in 76.3% of scenarios")
    print("• This includes both blank ends AND opponent scoring")
    print()
    print("The complete simulation shows:")
    blank_prob = result.summary_stats['blank_probability']
    opp_scores = result.summary_stats['team_b_scoring_probability']
    print(f"• Blank end: {blank_prob:.1%}")
    print(f"• Opponent scores: {opp_scores:.1%}")
    print(f"• Total (your P(0)): {blank_prob + opp_scores:.1%}")

def main():
    analyze_complete_end()

if __name__ == "__main__":
    main()