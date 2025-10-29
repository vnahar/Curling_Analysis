"""
Progressive ELO Training and Testing for 2025

This script:
1. Trains model on 2022-2024 with sequential ELO evolution
2. Tests on 2025 BUT updates ELOs progressively through 2025
3. Each 2025 prediction uses ELO ratings that include all previous 2025 games
4. Compares results to the original approach (frozen 2024 ELOs)

This is more realistic as ELOs continue to evolve in the test year.
"""

import pandas as pd
import numpy as np
import warnings
from typing import Dict, List, Tuple
from collections import defaultdict
import json
import math
import os
from datetime import datetime

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

TRAIN_YEARS = [2022, 2023, 2024]
TEST_YEAR = 2025
INITIAL_ELO = 1500
K_FACTOR = 32

OUTPUT_DIR = 'output'
MODEL_DIR = 'models'

# ============================================================================
# ELO CALCULATOR (Same as before)
# ============================================================================

class SequentialELOCalculator:
    """ELO calculator that maintains temporal integrity."""

    def __init__(self, initial_elo: float = 1500, k_factor: float = 32):
        self.initial_elo = initial_elo
        self.k_factor = k_factor
        self.team_elos: Dict[str, float] = defaultdict(lambda: initial_elo)
        self.elo_history: List[Dict] = []

    def get_team_elo(self, team_name: str) -> float:
        return self.team_elos[team_name]

    def update_elos(self, winner: str, loser: str, game_id: str = None):
        """Update ELO ratings after a game."""
        winner_elo = self.team_elos[winner]
        loser_elo = self.team_elos[loser]

        # Expected scores
        expected_winner = 1 / (1 + 10 ** ((loser_elo - winner_elo) / 400))
        expected_loser = 1 - expected_winner

        # Update ratings
        new_winner_elo = winner_elo + self.k_factor * (1 - expected_winner)
        new_loser_elo = loser_elo + self.k_factor * (0 - expected_loser)

        # Save history
        self.elo_history.append({
            'game_id': game_id,
            'winner': winner,
            'loser': loser,
            'winner_elo_before': winner_elo,
            'loser_elo_before': loser_elo,
            'winner_elo_after': new_winner_elo,
            'loser_elo_after': new_loser_elo,
            'winner_change': new_winner_elo - winner_elo,
            'loser_change': new_loser_elo - loser_elo
        })

        # Update stored values
        self.team_elos[winner] = new_winner_elo
        self.team_elos[loser] = new_loser_elo

# ============================================================================
# LOAD DATA
# ============================================================================

def load_games(data_file: str, years: List[int]) -> pd.DataFrame:
    """Load games for specified years."""
    print(f"\n📂 Loading games from {data_file}...")
    df = pd.read_excel(data_file, sheet_name='MensGameLogsFix')
    df = df[df['event_year'].isin(years)].copy()
    df['game_index'] = range(len(df))
    print(f"✅ Loaded {len(df)} games from years {years}")
    return df

def infer_hammer_from_end_scores(row):
    """Infer starting hammer from End 1 scoring."""
    end1_a = row.get('end1_team_a_score', np.nan)
    end1_b = row.get('end1_team_b_score', np.nan)

    if pd.isna(end1_a) or pd.isna(end1_b):
        return None

    if end1_a > 0 and end1_b == 0:
        return 'B'
    elif end1_b > 0 and end1_a == 0:
        return 'A'
    else:
        return None

# ============================================================================
# HELPER FUNCTIONS FOR JSON MODEL
# ============================================================================

def load_model_from_json(json_path: str) -> dict:
    """Load Poisson regression model from JSON file."""
    with open(json_path, 'r') as f:
        return json.load(f)

def poisson_pmf(k: int, lambda_val: float) -> float:
    """
    Calculate Poisson probability mass function: P(X=k) for given lambda.

    Formula: P(k) = (lambda^k * e^(-lambda)) / k!

    Args:
        k: Number of events (points scored)
        lambda_val: Expected value (lambda parameter)

    Returns:
        Probability of exactly k events occurring
    """
    if lambda_val < 0:
        raise ValueError("Lambda must be non-negative")
    if k < 0:
        return 0.0

    return (lambda_val ** k * math.exp(-lambda_val)) / math.factorial(k)

# ============================================================================
# PREDICTION FUNCTION
# ============================================================================

def predict_end_probabilities(model_json: dict, has_hammer: int, score_diff: int,
                               end_num: int, elo_diff: float) -> Tuple[float, dict]:
    """
    Generate probability distribution for an end using JSON model.

    Args:
        model_json: Model loaded from JSON file
        has_hammer: 1 if team has hammer, 0 otherwise
        score_diff: Current score differential
        end_num: End number (1-10)
        elo_diff: ELO difference between teams

    Returns:
        Tuple of (expected_points, probability_distribution)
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
        probs[k] = poisson_pmf(k, lambda_val)
    probs[5] = 1 - sum(probs.values())  # P(5+)

    return lambda_val, probs

# ============================================================================
# PROGRESSIVE ELO TESTING
# ============================================================================

def progressive_elo_test_2025(data_file: str, model, elo_calc: SequentialELOCalculator):
    """
    Test on 2025 with PROGRESSIVE ELO updates.

    Key difference from original:
    - After each 2025 game, update ELOs
    - Next 2025 game uses updated ELOs (not frozen 2024 ELOs)
    """
    print("\n" + "="*80)
    print("PROGRESSIVE ELO TESTING ON 2025")
    print("="*80)

    # Load 2025 games
    games_df = load_games(data_file, [TEST_YEAR])

    all_predictions = []
    correct_top1 = 0
    correct_top2 = 0
    total_ends = 0
    total_abs_error = 0.0

    # Track ELO changes during 2025
    elo_changes_2025 = []

    print(f"\n🔄 Testing on {len(games_df)} games from {TEST_YEAR}...")
    print("   (ELOs will update progressively through 2025)\n")

    for idx, (_, game) in enumerate(games_df.iterrows(), 1):
        if idx % 100 == 0:
            print(f"  Tested {idx}/{len(games_df)} games...")

        team_a = game['team_a_name']
        team_b = game['team_b_name']
        winner = game['winner_name']

        # Get CURRENT ELO ratings (includes all previous 2025 games)
        team_a_elo_before = elo_calc.get_team_elo(team_a)
        team_b_elo_before = elo_calc.get_team_elo(team_b)

        # Simulate game end-by-end
        starting_hammer = infer_hammer_from_end_scores(game)
        if starting_hammer is None:
            starting_hammer = 'A'

        current_hammer = starting_hammer
        score_a = 0
        score_b = 0

        for end_num in range(1, 11):
            end_a_col = f'end{end_num}_team_a_score'
            end_b_col = f'end{end_num}_team_b_score'

            if end_a_col not in game or end_b_col not in game:
                break

            end_a_score = game.get(end_a_col, np.nan)
            end_b_score = game.get(end_b_col, np.nan)

            try:
                end_a_score = float(end_a_score) if pd.notna(end_a_score) else np.nan
                end_b_score = float(end_b_score) if pd.notna(end_b_score) else np.nan
            except (ValueError, TypeError):
                break

            if pd.isna(end_a_score) or pd.isna(end_b_score):
                break

            # Calculate game state
            score_diff_a = score_a - score_b
            score_diff_b = score_b - score_a
            elo_diff = team_a_elo_before - team_b_elo_before

            # Make prediction for hammer team
            if current_hammer == 'A':
                expected, probs = predict_end_probabilities(
                    model, 1, score_diff_a, end_num, elo_diff
                )
                hammer_team = team_a
                actual_points = int(end_a_score) if end_a_score > 0 else 0
            else:
                expected, probs = predict_end_probabilities(
                    model, 1, score_diff_b, end_num, -elo_diff
                )
                hammer_team = team_b
                actual_points = int(end_b_score) if end_b_score > 0 else 0

            # Determine actual outcome
            if end_a_score > 0 and end_b_score == 0:
                scoring_team = 'A'
                next_hammer = 'B'
            elif end_b_score > 0 and end_a_score == 0:
                scoring_team = 'B'
                next_hammer = 'A'
            else:
                scoring_team = None
                next_hammer = current_hammer

            # Check accuracy
            prob_list = [(k, probs[k]) for k in range(6)]
            prob_list.sort(key=lambda x: x[1], reverse=True)
            top1_pred = prob_list[0][0]
            top2_pred = [prob_list[0][0], prob_list[1][0]]

            if actual_points == top1_pred:
                correct_top1 += 1
            if actual_points in top2_pred:
                correct_top2 += 1

            abs_error = abs(expected - actual_points)
            total_abs_error += abs_error
            total_ends += 1

            # Save prediction record
            all_predictions.append({
                'game_id': game['game_id'],
                'event_name': game['event_name'],
                'event_year': game['event_year'],
                'team_a': team_a,
                'team_b': team_b,
                'end_number': end_num,
                'hammer_team': hammer_team,
                'current_hammer': current_hammer,
                'score_a_before': score_a,
                'score_b_before': score_b,
                'score_diff': score_diff_a if current_hammer == 'A' else score_diff_b,
                'team_a_elo': team_a_elo_before,
                'team_b_elo': team_b_elo_before,
                'elo_diff': elo_diff if current_hammer == 'A' else -elo_diff,
                'predicted_expected': expected,
                'prob_0': probs[0],
                'prob_1': probs[1],
                'prob_2': probs[2],
                'prob_3': probs[3],
                'prob_4': probs[4],
                'prob_5plus': probs[5],
                'actual_points': actual_points,
                'scoring_team': scoring_team,
                'top1_correct': actual_points == top1_pred,
                'top2_correct': actual_points in top2_pred,
                'abs_error': abs_error
            })

            # Update score and hammer
            score_a += end_a_score
            score_b += end_b_score
            current_hammer = next_hammer

        # ⭐ KEY DIFFERENCE: Update ELO AFTER this 2025 game
        loser = team_b if winner == team_a else team_a
        elo_calc.update_elos(winner, loser, game_id=game['game_id'])

        # Track ELO changes
        team_a_elo_after = elo_calc.get_team_elo(team_a)
        team_b_elo_after = elo_calc.get_team_elo(team_b)

        elo_changes_2025.append({
            'game_id': game['game_id'],
            'game_number': idx,
            'team_a': team_a,
            'team_b': team_b,
            'winner': winner,
            'team_a_elo_before': team_a_elo_before,
            'team_b_elo_before': team_b_elo_before,
            'team_a_elo_after': team_a_elo_after,
            'team_b_elo_after': team_b_elo_after,
            'team_a_change': team_a_elo_after - team_a_elo_before,
            'team_b_change': team_b_elo_after - team_b_elo_before
        })

    # Calculate metrics
    top1_accuracy = correct_top1 / total_ends * 100
    top2_accuracy = correct_top2 / total_ends * 100
    avg_abs_error = total_abs_error / total_ends

    print(f"\n✅ Progressive ELO testing complete!")
    print(f"\n📊 RESULTS:")
    print(f"   Total ends predicted: {total_ends}")
    print(f"   Top-1 accuracy: {top1_accuracy:.1f}%")
    print(f"   Top-2 accuracy: {top2_accuracy:.1f}%")
    print(f"   Average absolute error: {avg_abs_error:.3f} points")

    # Save predictions
    pred_df = pd.DataFrame(all_predictions)
    pred_file = f"{OUTPUT_DIR}/progressive_elo_predictions_2025.csv"
    pred_df.to_csv(pred_file, index=False)
    print(f"\n✅ Saved {len(pred_df)} predictions to {pred_file}")

    # Save ELO changes during 2025
    elo_changes_df = pd.DataFrame(elo_changes_2025)
    elo_changes_file = f"{OUTPUT_DIR}/elo_changes_during_2025.csv"
    elo_changes_df.to_csv(elo_changes_file, index=False)
    print(f"✅ Saved 2025 ELO evolution to {elo_changes_file}")

    # Export final ELOs after 2025
    final_elos = pd.DataFrame([
        {'team': team, 'elo': elo}
        for team, elo in sorted(elo_calc.team_elos.items(), key=lambda x: x[1], reverse=True)
    ])
    final_elo_file = f"{OUTPUT_DIR}/elo_ratings_end_of_2025_progressive.csv"
    final_elos.to_csv(final_elo_file, index=False)
    print(f"✅ Saved final 2025 ELOs to {final_elo_file}")

    return pred_df, elo_changes_df

# ============================================================================
# COMPARISON ANALYSIS
# ============================================================================

def compare_approaches():
    """Compare original (frozen ELO) vs progressive ELO approach."""
    print("\n" + "="*80)
    print("COMPARING FROZEN ELO vs PROGRESSIVE ELO APPROACHES")
    print("="*80)

    # Load both prediction sets
    original_file = f"{OUTPUT_DIR}/backtest_predictions_2025.csv"
    progressive_file = f"{OUTPUT_DIR}/progressive_elo_predictions_2025.csv"

    if not os.path.exists(original_file):
        print(f"\n⚠️  Original predictions not found at {original_file}")
        return

    if not os.path.exists(progressive_file):
        print(f"\n⚠️  Progressive predictions not found at {progressive_file}")
        return

    original = pd.read_csv(original_file)
    progressive = pd.read_csv(progressive_file)

    print(f"\n📊 Loaded predictions:")
    print(f"   Original (frozen ELO): {len(original)} ends")
    print(f"   Progressive ELO: {len(progressive)} ends")

    # Calculate metrics
    orig_top1 = (original['top1_correct'].sum() / len(original) * 100)
    orig_top2 = (original['top2_correct'].sum() / len(original) * 100)
    orig_mae = original['abs_error'].mean()

    prog_top1 = (progressive['top1_correct'].sum() / len(progressive) * 100)
    prog_top2 = (progressive['top2_correct'].sum() / len(progressive) * 100)
    prog_mae = progressive['abs_error'].mean()

    print(f"\n📈 COMPARISON:")
    print(f"\n{'Metric':<25} {'Frozen ELO':>15} {'Progressive ELO':>18} {'Difference':>12}")
    print("-" * 75)
    print(f"{'Top-1 Accuracy':<25} {orig_top1:>14.1f}% {prog_top1:>17.1f}% {prog_top1-orig_top1:>11.1f}%")
    print(f"{'Top-2 Accuracy':<25} {orig_top2:>14.1f}% {prog_top2:>17.1f}% {prog_top2-orig_top2:>11.1f}%")
    print(f"{'Average Error':<25} {orig_mae:>14.3f}  {prog_mae:>17.3f}  {prog_mae-orig_mae:>11.3f}")

    # Analyze ELO differences
    print(f"\n🔍 Analyzing ELO evolution differences...")

    # Merge predictions to see where ELOs diverged
    merged = pd.merge(
        original[['game_id', 'end_number', 'elo_diff']],
        progressive[['game_id', 'end_number', 'elo_diff', 'team_a_elo', 'team_b_elo']],
        on=['game_id', 'end_number'],
        suffixes=('_frozen', '_progressive')
    )

    elo_diff_change = (merged['elo_diff_progressive'] - merged['elo_diff_frozen']).abs()

    print(f"   Average ELO difference divergence: {elo_diff_change.mean():.1f} points")
    print(f"   Max ELO difference divergence: {elo_diff_change.max():.1f} points")
    print(f"   Ends with >50 point divergence: {(elo_diff_change > 50).sum()}")

    # Save comparison report
    comparison = pd.DataFrame([{
        'approach': 'Frozen ELO (Original)',
        'top1_accuracy': orig_top1,
        'top2_accuracy': orig_top2,
        'avg_error': orig_mae,
        'total_ends': len(original)
    }, {
        'approach': 'Progressive ELO',
        'top1_accuracy': prog_top1,
        'top2_accuracy': prog_top2,
        'avg_error': prog_mae,
        'total_ends': len(progressive)
    }])

    comparison_file = f"{OUTPUT_DIR}/frozen_vs_progressive_comparison.csv"
    comparison.to_csv(comparison_file, index=False)
    print(f"\n✅ Saved comparison to {comparison_file}")

    # Determine which is better
    print(f"\n🏆 VERDICT:")
    if prog_top2 > orig_top2:
        improvement = prog_top2 - orig_top2
        print(f"   Progressive ELO is BETTER by {improvement:.1f}% (top-2 accuracy)")
    elif prog_top2 < orig_top2:
        degradation = orig_top2 - prog_top2
        print(f"   Frozen ELO is BETTER by {degradation:.1f}% (top-2 accuracy)")
    else:
        print(f"   Both approaches have IDENTICAL performance")

    if prog_mae < orig_mae:
        improvement = orig_mae - prog_mae
        print(f"   Progressive ELO has LOWER error by {improvement:.3f} points")
    elif prog_mae > orig_mae:
        degradation = prog_mae - orig_mae
        print(f"   Frozen ELO has LOWER error by {degradation:.3f} points")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function."""
    print("\n" + "="*80)
    print("PROGRESSIVE ELO TRAINING AND TESTING SYSTEM")
    print("="*80)
    print(f"\nTraining Period: {TRAIN_YEARS}")
    print(f"Testing Period: {TEST_YEAR} (with progressive ELO updates)")
    print(f"Initial ELO: {INITIAL_ELO}")
    print(f"K-Factor: {K_FACTOR}")

    data_file = 'data/Curling Data.xlsx'

    # Load existing model from JSON (converted from pkl)
    model_file = f"{MODEL_DIR}/poisson_model_10_17_25.json"

    if not os.path.exists(model_file):
        print(f"\n❌ Model not found at {model_file}")
        print("   Please convert the .pkl model to JSON first using extract_model_to_json.py")
        return

    print(f"\n📦 Loading trained model from {model_file}...")
    model = load_model_from_json(model_file)
    print("✅ Model loaded (JSON format)")
    print(f"   Intercept: {model['intercept']:.4f}")
    print(f"   Coefficients: {list(model['coefficients'].keys())}")

    # Load ELO ratings from end of 2024
    elo_file = f"{OUTPUT_DIR}/elo_ratings_end_of_2024.csv"

    if not os.path.exists(elo_file):
        print(f"\n❌ ELO ratings not found at {elo_file}")
        print("   Please run backtest_system.py first to generate ELO ratings")
        return

    print(f"\n📦 Loading ELO ratings from end of 2024...")
    elo_df = pd.read_csv(elo_file)

    # Initialize ELO calculator with 2024 end ratings
    elo_calc = SequentialELOCalculator(initial_elo=INITIAL_ELO, k_factor=K_FACTOR)
    for _, row in elo_df.iterrows():
        elo_calc.team_elos[row['team']] = row['elo']

    print(f"✅ Loaded ELO ratings for {len(elo_df)} teams")
    print(f"   ELO range: {elo_df['elo'].min():.0f} to {elo_df['elo'].max():.0f}")

    # Test on 2025 with progressive ELO updates
    predictions_df, elo_changes_df = progressive_elo_test_2025(data_file, model, elo_calc)

    # Compare to original approach
    compare_approaches()

    print("\n" + "="*80)
    print("✅ PROGRESSIVE ELO TESTING COMPLETE!")
    print("="*80)
    print(f"\nCheck {OUTPUT_DIR}/ for results:")
    print(f"  - progressive_elo_predictions_2025.csv")
    print(f"  - elo_changes_during_2025.csv")
    print(f"  - elo_ratings_end_of_2025_progressive.csv")
    print(f"  - frozen_vs_progressive_comparison.csv")

if __name__ == "__main__":
    main()
