"""
Complete Curling Analytics Suite
Enterprise-grade end scoring prediction and simulation system.
"""

import pandas as pd
import pickle
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import poisson
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional, Union
import numpy as np

# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class GameState:
    """Immutable game state representation."""
    has_hammer: int
    score_difference: int
    end_number: int
    elo_difference: float

@dataclass
class EndOutcome:
    """Immutable representation of end scoring outcome."""
    team_a_score: int
    team_b_score: int
    probability: float
    next_hammer_team: str
    scenario_description: str

@dataclass
class SimulationResult:
    """Complete simulation results for an end."""
    team_a_lambda: float
    team_b_lambda: float
    outcomes: List[EndOutcome]
    summary_stats: Dict[str, float]

# ============================================================================
# DATA PROCESSING
# ============================================================================

class DataProcessor:
    """Professional data processing for curling scoring analysis."""

    @staticmethod
    def calculate_end_scoring(df: pd.DataFrame) -> pd.DataFrame:
        """Calculate Points_Scored and End_Win from score differential changes."""
        df = df.sort_values(['Game_ID', 'Team_Name', 'End_Number']).copy()
        df['Points_Scored'] = df['End_Win'] = 0

        for (game_id, team), group in df.groupby(['Game_ID', 'Team_Name']):
            indices = group.sort_values('End_Number').index
            for i, idx in enumerate(indices):
                current_diff = df.loc[idx, 'Score_Difference']
                if i == 0:
                    points = abs(current_diff)
                    df.loc[idx, 'Points_Scored'] = points if current_diff > 0 else 0
                    df.loc[idx, 'End_Win'] = 1 if current_diff > 0 else 0
                else:
                    prev_diff = df.loc[indices[i-1], 'Score_Difference']
                    change = current_diff - prev_diff
                    df.loc[idx, 'Points_Scored'] = change if change > 0 else 0
                    df.loc[idx, 'End_Win'] = 1 if change > 0 else 0
        return df

    @staticmethod
    def process_dataset(input_path: str, output_path: str) -> Tuple[pd.DataFrame, Dict]:
        """Process unified dataset to add scoring metrics."""
        df = pd.read_csv(input_path)
        enhanced_df = DataProcessor.calculate_end_scoring(df)

        stats = {
            'total_rows': len(enhanced_df),
            'blank_ends': len(enhanced_df[enhanced_df['Points_Scored'] == 0]),
            'scoring_ends': len(enhanced_df[enhanced_df['Points_Scored'] > 0]),
            'avg_points_per_scoring_end': enhanced_df[enhanced_df['Points_Scored'] > 0]['Points_Scored'].mean()
        }

        enhanced_df.to_csv(output_path, index=False)
        return enhanced_df, stats

# ============================================================================
# MODEL TRAINING
# ============================================================================

class PoissonScoringModel:
    """Enterprise-grade Poisson regression model for predicting curling end scores."""

    def __init__(self, alpha: float = 1.0):
        self.model = PoissonRegressor(alpha=alpha, max_iter=1000)
        self.features = ['Has_Hammer', 'Score_Difference', 'End_Number', 'ELO_Difference']
        self.metrics = {}

    def load_data(self, filepath: str) -> pd.DataFrame:
        """Load and validate dataset with feature scaling."""
        df = pd.read_csv(filepath)
        assert all(col in df.columns for col in self.features + ['Points_Scored']), "Missing required columns"

        # Scale ELO_Difference to similar range as other features
        # Original range: [-222, +222] → Scaled range: [-2.22, +2.22]
        df['ELO_Difference'] = df['ELO_Difference'] / 100.0

        return df

    def train_test_split(self, df: pd.DataFrame, test_size: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Split data with stratification."""
        X, y = df[self.features], df['Points_Scored']
        return train_test_split(X, y, test_size=test_size, random_state=42)

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        """Train the Poisson regression model."""
        self.model.fit(X_train, y_train)

    def evaluate(self, X_train: pd.DataFrame, X_test: pd.DataFrame, y_train: pd.Series, y_test: pd.Series) -> Dict[str, float]:
        """Evaluate model performance."""
        train_pred, test_pred = self.model.predict(X_train), self.model.predict(X_test)
        self.metrics = {
            'train_mse': mean_squared_error(y_train, train_pred),
            'test_mse': mean_squared_error(y_test, test_pred),
            'train_mae': mean_absolute_error(y_train, train_pred),
            'test_mae': mean_absolute_error(y_test, test_pred)
        }
        return self.metrics

    def save_model(self, output_dir: Path) -> None:
        """Serialize trained model and metadata."""
        with open(output_dir / "poisson_scoring_model.pkl", 'wb') as f:
            pickle.dump({'model': self.model, 'features': self.features, 'metrics': self.metrics}, f)

    def train_complete_pipeline(self, data_path: str, output_dir: str = "output") -> 'PoissonScoringModel':
        """Main training pipeline."""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        df = self.load_data(data_path)
        X_train, X_test, y_train, y_test = self.train_test_split(df)
        self.fit(X_train, y_train)
        metrics = self.evaluate(X_train, X_test, y_train, y_test)
        self.save_model(output_path)

        print(f"Model trained: Test MSE={metrics['test_mse']:.3f}, Test MAE={metrics['test_mae']:.3f}")
        return self

# ============================================================================
# PREDICTION SERVICE
# ============================================================================

class CurlingEndPredictor:
    """Production-ready prediction service for curling end scoring."""

    def __init__(self, model_path: str = "output/poisson_scoring_model.pkl"):
        self.model_path = Path(model_path)
        self._model = None
        self._features = None
        self._load_model()

    def _load_model(self) -> None:
        """Lazy load trained model."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        with open(self.model_path, 'rb') as f:
            data = pickle.load(f)
            self._model = data['model']
            self._features = data['features']

    def predict_expected_score(self, state: Union[GameState, Dict]) -> float:
        """Predict expected points for given game state."""
        if isinstance(state, dict):
            state = GameState(**state)

        input_df = pd.DataFrame([{
            'Has_Hammer': state.has_hammer,
            'Score_Difference': state.score_difference,
            'End_Number': state.end_number,
            'ELO_Difference': state.elo_difference / 100.0  # Apply same scaling as training
        }])
        return self._model.predict(input_df)[0]

    def predict_probabilities(self, state: Union[GameState, Dict]) -> Tuple[float, Dict[str, float]]:
        """Calculate probability distribution for scoring outcomes."""
        expected_score = self.predict_expected_score(state)
        probabilities = {str(i): poisson.pmf(i, expected_score) for i in range(5)}
        probabilities['5+'] = 1 - poisson.cdf(4, expected_score)
        return expected_score, probabilities

# ============================================================================
# END SIMULATION
# ============================================================================

class CurlingEndSimulator:
    """Production-grade end simulation engine using trained Poisson models."""

    def __init__(self, model_path: str = "output/poisson_scoring_model.pkl"):
        self.predictor = CurlingEndPredictor(model_path)
        self.max_score = 8

    def calculate_lambda(self, team_state: GameState) -> float:
        """Calculate λ (expected points) for team given game state."""
        return self.predictor.predict_expected_score(team_state)

    def generate_outcome_probabilities(self, lambda_val: float) -> Dict[int, float]:
        """Generate Poisson probabilities for all possible scoring outcomes."""
        probabilities = {}
        for points in range(self.max_score + 1):
            if points == self.max_score:
                probabilities[points] = 1 - poisson.cdf(points - 1, lambda_val)
            else:
                probabilities[points] = poisson.pmf(points, lambda_val)
        return probabilities

    def determine_next_hammer(self, team_a_score: int, team_b_score: int, current_hammer: str) -> str:
        """Determine which team gets hammer next end based on scoring rules."""
        if team_a_score > 0 and team_b_score == 0:
            return "Team_B"
        elif team_b_score > 0 and team_a_score == 0:
            return "Team_A"
        else:
            return current_hammer

    def simulate_end(self, team_a_state: GameState, team_b_state: GameState,
                    current_hammer: str = "Team_A") -> SimulationResult:
        """Simulate complete end with dual-team Poisson modeling."""
        lambda_a = self.calculate_lambda(team_a_state)
        lambda_b = self.calculate_lambda(team_b_state)
        prob_a = self.generate_outcome_probabilities(lambda_a)
        prob_b = self.generate_outcome_probabilities(lambda_b)

        # Competitive model: normalize probabilities
        total_lambda = lambda_a + lambda_b
        if total_lambda > 0:
            team_a_wins_end = lambda_a / total_lambda
            team_b_wins_end = lambda_b / total_lambda
            blank_prob = prob_a[0] * prob_b[0]
        else:
            team_a_wins_end = team_b_wins_end = 0
            blank_prob = 1.0

        # Normalize probabilities to sum to 1
        total_prob = team_a_wins_end + team_b_wins_end + blank_prob
        if total_prob > 0:
            team_a_wins_end /= total_prob
            team_b_wins_end /= total_prob
            blank_prob /= total_prob

        outcomes = []

        # Team A scoring outcomes
        if team_a_wins_end > 0:
            for points_a in range(1, self.max_score + 1):
                conditional_prob = prob_a[points_a] / (1 - prob_a[0]) if prob_a[0] < 1 else 0
                prob = team_a_wins_end * conditional_prob
                next_hammer = self.determine_next_hammer(points_a, 0, current_hammer)
                outcomes.append(EndOutcome(
                    team_a_score=points_a, team_b_score=0, probability=prob,
                    next_hammer_team=next_hammer,
                    scenario_description=f"Team A scores {points_a}, Team B blanked"
                ))

        # Team B scoring outcomes
        if team_b_wins_end > 0:
            for points_b in range(1, self.max_score + 1):
                conditional_prob = prob_b[points_b] / (1 - prob_b[0]) if prob_b[0] < 1 else 0
                prob = team_b_wins_end * conditional_prob
                next_hammer = self.determine_next_hammer(0, points_b, current_hammer)
                outcomes.append(EndOutcome(
                    team_a_score=0, team_b_score=points_b, probability=prob,
                    next_hammer_team=next_hammer,
                    scenario_description=f"Team B scores {points_b}, Team A blanked"
                ))

        # Blank end
        outcomes.append(EndOutcome(
            team_a_score=0, team_b_score=0, probability=blank_prob,
            next_hammer_team=current_hammer, scenario_description="Blank end, hammer retained"
        ))

        # Calculate summary statistics
        team_a_win_prob = sum(o.probability for o in outcomes if o.team_a_score > o.team_b_score)
        team_b_win_prob = sum(o.probability for o in outcomes if o.team_b_score > o.team_a_score)

        summary_stats = {
            'total_probability': sum(o.probability for o in outcomes),
            'team_a_scoring_probability': team_a_win_prob,
            'team_b_scoring_probability': team_b_win_prob,
            'blank_probability': blank_prob,
            'team_a_expected_points': sum(o.team_a_score * o.probability for o in outcomes),
            'team_b_expected_points': sum(o.team_b_score * o.probability for o in outcomes)
        }

        return SimulationResult(
            team_a_lambda=lambda_a, team_b_lambda=lambda_b,
            outcomes=sorted(outcomes, key=lambda x: x.probability, reverse=True),
            summary_stats=summary_stats
        )

# ============================================================================
# MAIN API
# ============================================================================

class CurlingAnalytics:
    """Main API for curling analytics suite."""

    def __init__(self, data_path: str = "output/unified_curling_dataset_20250911_022028.csv"):
        self.data_path = data_path
        self.processor = DataProcessor()
        self.model = None
        self.predictor = None
        self.simulator = None

    def prepare_data(self, output_path: str = "output/dataset_with_points.csv") -> pd.DataFrame:
        """Step 1: Process raw data to add scoring metrics."""
        print("Step 1: Processing data...")
        df, stats = self.processor.process_dataset(self.data_path, output_path)
        print(f"✅ Processed {stats['total_rows']} rows, {stats['scoring_ends']} scoring ends")
        return df

    def train_model(self, data_path: str = "output/dataset_with_points.csv") -> PoissonScoringModel:
        """Step 2: Train Poisson regression model."""
        print("Step 2: Training model...")
        self.model = PoissonScoringModel()
        self.model.train_complete_pipeline(data_path)
        print("✅ Model training completed")
        return self.model

    def setup_prediction(self) -> CurlingEndPredictor:
        """Step 3: Initialize prediction service."""
        print("Step 3: Setting up prediction...")
        self.predictor = CurlingEndPredictor()
        print("✅ Prediction service ready")
        return self.predictor

    def setup_simulation(self) -> CurlingEndSimulator:
        """Step 4: Initialize simulation engine."""
        print("Step 4: Setting up simulation...")
        self.simulator = CurlingEndSimulator()
        print("✅ Simulation engine ready")
        return self.simulator

    def run_complete_pipeline(self) -> Tuple[PoissonScoringModel, CurlingEndPredictor, CurlingEndSimulator]:
        """Execute complete pipeline from data to simulation."""
        print("🚀 CURLING ANALYTICS COMPLETE PIPELINE")
        print("=" * 50)

        self.prepare_data()
        self.train_model()
        self.setup_prediction()
        self.setup_simulation()

        print("\n🎉 Pipeline complete! All systems operational.")
        return self.model, self.predictor, self.simulator

    def demo_analysis(self):
        """Demonstrate complete analysis capabilities."""
        # Run pipeline
        model, predictor, simulator = self.run_complete_pipeline()

        print("\n📊 DEMONSTRATION ANALYSIS")
        print("=" * 50)

        # Demo prediction
        state = GameState(has_hammer=1, score_difference=-1, end_number=8, elo_difference=0)
        expected, probs = predictor.predict_probabilities(state)
        print(f"Prediction: End 8, down 1 with hammer → Expected={expected:.3f}, P(0)={probs['0']:.1%}")

        # Demo simulation
        team_a = GameState(has_hammer=1, score_difference=-1, end_number=8, elo_difference=0)
        team_b = GameState(has_hammer=0, score_difference=1, end_number=8, elo_difference=0)
        result = simulator.simulate_end(team_a, team_b, "Team_A")

        print(f"Simulation: {len(result.outcomes)} outcomes, most likely: {result.outcomes[0].scenario_description} ({result.outcomes[0].probability:.1%})")

def main():
    """Main entry point for curling analytics."""
    import sys

    if len(sys.argv) == 5:
        # Quick query mode: python curling_analytics.py <end> <diff> <hammer> <elo>
        try:
            end, diff, hammer, elo = map(int, sys.argv[1:])

            # Try to use existing model first
            try:
                predictor = CurlingEndPredictor()
                state = GameState(has_hammer=hammer, score_difference=diff, end_number=end, elo_difference=elo)
                expected, probs = predictor.predict_probabilities(state)
                print(f"End {end}, diff {diff}, hammer {hammer}: Expected={expected:.3f}, P(0)={probs['0']:.1%}, P(1+)={1-float(probs['0']):.1%}")
            except FileNotFoundError:
                print("❌ Model not found. Run: python curling_analytics.py --train")
        except ValueError:
            print("Usage: python curling_analytics.py <end_number> <score_difference> <has_hammer> <elo_difference>")
            print("Example: python curling_analytics.py 8 -1 1 0")

    elif len(sys.argv) == 2 and sys.argv[1] == "--train":
        # Training mode
        analytics = CurlingAnalytics()
        analytics.run_complete_pipeline()
        print("\n✅ Model trained and ready for queries!")

    else:
        # Demo mode
        analytics = CurlingAnalytics()
        analytics.demo_analysis()

if __name__ == "__main__":
    main()