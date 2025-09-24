#!/usr/bin/env python3
"""Fast curling end prediction queries."""

import warnings
warnings.filterwarnings('ignore')  # Suppress sklearn warnings

import sys
from curling_analytics import CurlingEndPredictor, GameState

def query_end(end_number, score_difference, has_hammer, elo_difference=0):
    """Quick end prediction query."""
    try:
        predictor = CurlingEndPredictor()
        state = GameState(
            has_hammer=has_hammer,
            score_difference=score_difference,
            end_number=end_number,
            elo_difference=elo_difference
        )
        expected, probs = predictor.predict_probabilities(state)

        # Detailed probability breakdown
        p0 = float(probs['0'])
        p1 = float(probs['1'])
        p2 = float(probs['2'])
        p3 = float(probs['3'])
        p4 = float(probs['4'])
        p5plus = float(probs['5+'])

        return f"End {end_number}, diff {score_difference}, hammer {has_hammer}: Expected={expected:.3f} | P(0)={p0:.1%} P(1)={p1:.1%} P(2)={p2:.1%} P(3)={p3:.1%} P(4+)={p4+p5plus:.1%}"

    except FileNotFoundError:
        return "❌ Model not found. Train first: python curling_analytics.py --train"
    except Exception as e:
        return f"❌ Error: {e}"

if __name__ == "__main__":
    if len(sys.argv) == 5:
        end, diff, hammer, elo = map(int, sys.argv[1:])
        print(query_end(end, diff, hammer, elo))
    elif len(sys.argv) == 4:
        end, diff, hammer = map(int, sys.argv[1:])
        print(query_end(end, diff, hammer))
    else:
        print("Usage: python query.py <end> <score_diff> <has_hammer> [elo_diff]")
        print("Example: python query.py 8 -1 1")
        print("         python query.py 10 0 0 25")