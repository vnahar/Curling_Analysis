import pandas as pd
import pickle
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import poisson
from dataclasses import dataclass
from typing import Dict, List, Tuple, Union

@dataclass
class GameState:
    has_hammer: int
    score_difference: int
    end_number: int
    elo_difference: float

@dataclass
class EndOutcome:
    team_a_score: int
    team_b_score: int
    probability: float
    next_hammer_team: str
    scenario_description: str

@dataclass
class SimulationResult:
    team_a_lambda: float
    team_b_lambda: float
    outcomes: List[EndOutcome]
    summary_stats: Dict[str, float]

class DataProcessor:
    @staticmethod
    def calculate_end_scoring(df: pd.DataFrame) -> pd.DataFrame:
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

class PoissonScoringModel:
    def __init__(self, alpha: float = 1.0):
        self.model = PoissonRegressor(alpha=alpha, max_iter=1000)
        self.features = ['Has_Hammer', 'Score_Difference', 'End_Number', 'ELO_Difference']
        self.metrics = {}

    def load_data(self, filepath: str) -> pd.DataFrame:
        df = pd.read_csv(filepath)
        assert all(col in df.columns for col in self.features + ['Points_Scored']), "Missing required columns"
        df['ELO_Difference'] = df['ELO_Difference'] / 100.0  # Scale ELO to [-2.22, +2.22] range
        return df

    def train_test_split(self, df: pd.DataFrame, test_size: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        X, y = df[self.features], df['Points_Scored']
        return train_test_split(X, y, test_size=test_size, random_state=42)

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        self.model.fit(X_train, y_train)

    def evaluate(self, X_train: pd.DataFrame, X_test: pd.DataFrame, y_train: pd.Series, y_test: pd.Series) -> Dict[str, float]:
        train_pred, test_pred = self.model.predict(X_train), self.model.predict(X_test)
        self.metrics = {
            'train_mse': mean_squared_error(y_train, train_pred),
            'test_mse': mean_squared_error(y_test, test_pred),
            'train_mae': mean_absolute_error(y_train, train_pred),
            'test_mae': mean_absolute_error(y_test, test_pred)
        }
        return self.metrics

    def save_model(self, output_dir: Path) -> None:
        with open(output_dir / "poisson_scoring_model.pkl", 'wb') as f:
            pickle.dump({'model': self.model, 'features': self.features, 'metrics': self.metrics}, f)

    def train_complete_pipeline(self, data_path: str, output_dir: str = "output") -> 'PoissonScoringModel':
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        df = self.load_data(data_path)
        X_train, X_test, y_train, y_test = self.train_test_split(df)
        self.fit(X_train, y_train)
        self.evaluate(X_train, X_test, y_train, y_test)
        self.save_model(output_path)
        return self

class CurlingEndPredictor:
    def __init__(self, model_path: str = "output/poisson_scoring_model.pkl"):
        self.model_path = Path(model_path)
        self._model = None
        self._features = None
        self._load_model()

    def _load_model(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        with open(self.model_path, 'rb') as f:
            data = pickle.load(f)
            self._model = data['model']
            self._features = data['features']

    def predict_expected_score(self, state: Union[GameState, Dict]) -> float:
        if isinstance(state, dict):
            state = GameState(**state)
        input_df = pd.DataFrame([{
            'Has_Hammer': state.has_hammer,
            'Score_Difference': state.score_difference,
            'End_Number': state.end_number,
            'ELO_Difference': state.elo_difference / 100.0
        }])
        return self._model.predict(input_df)[0]

    def predict_probabilities(self, state: Union[GameState, Dict]) -> Tuple[float, Dict[str, float]]:
        expected_score = self.predict_expected_score(state)
        probabilities = {str(i): poisson.pmf(i, expected_score) for i in range(5)}
        probabilities['5+'] = 1 - poisson.cdf(4, expected_score)
        return expected_score, probabilities

class CurlingEndSimulator:
    def __init__(self, model_path: str = "output/poisson_scoring_model.pkl"):
        self.predictor = CurlingEndPredictor(model_path)

    def simulate_end(self, team_a_state: GameState, team_b_state: GameState) -> SimulationResult:
        lambda_a = self.predictor.predict_expected_score(team_a_state)
        lambda_b = self.predictor.predict_expected_score(team_b_state)

        outcomes = []
        for a_score in range(6):
            for b_score in range(6):
                if a_score == 0 and b_score == 0:
                    continue
                if a_score > 0 and b_score > 0:
                    continue

                prob_a = poisson.pmf(a_score, lambda_a) if b_score == 0 else 0
                prob_b = poisson.pmf(b_score, lambda_b) if a_score == 0 else 0
                total_prob = prob_a + prob_b

                if total_prob > 0.001:
                    next_hammer = "Team_B" if a_score > 0 else "Team_A"
                    if a_score > 0:
                        desc = f"Team_A scores {a_score}"
                    else:
                        desc = f"Team_B scores {b_score}"

                    outcomes.append(EndOutcome(a_score, b_score, total_prob, next_hammer, desc))

        outcomes.sort(key=lambda x: x.probability, reverse=True)

        summary_stats = {
            'expected_team_a': lambda_a,
            'expected_team_b': lambda_b,
            'total_scenarios': len(outcomes)
        }

        return SimulationResult(lambda_a, lambda_b, outcomes, summary_stats)

class CurlingAnalytics:
    def __init__(self):
        self.output_dir = Path("output")
        self.output_dir.mkdir(exist_ok=True)

    def run_complete_pipeline(self) -> Tuple[PoissonScoringModel, CurlingEndPredictor, CurlingEndSimulator]:
        # Find unified dataset
        dataset_files = list(self.output_dir.glob("unified_curling_dataset_*.csv"))
        if not dataset_files:
            raise FileNotFoundError("No unified dataset found. Run unified_curling_dataset.py first.")

        latest_dataset = max(dataset_files, key=lambda x: x.stat().st_mtime)

        # Train model
        model = PoissonScoringModel().train_complete_pipeline(str(latest_dataset))
        predictor = CurlingEndPredictor()
        simulator = CurlingEndSimulator()

        return model, predictor, simulator

def main():
    import sys

    if len(sys.argv) == 5:
        try:
            end, diff, hammer, elo = map(int, sys.argv[1:])
            try:
                predictor = CurlingEndPredictor()
                state = GameState(has_hammer=hammer, score_difference=diff, end_number=end, elo_difference=elo)
                expected, probs = predictor.predict_probabilities(state)
                print(f"End {end}, diff {diff}, hammer {hammer}: Expected={expected:.3f}, P(0)={probs['0']:.1%}, P(1)={probs['1']:.1%}, P(2)={probs['2']:.1%}, P(3)={probs['3']:.1%}, P(4)={probs['4']:.1%}, P(5+)={probs['5+']:.1%}")
            except FileNotFoundError:
                print("Model not found. Run: python curling_analytics.py --train")
        except ValueError:
            print("Usage: python curling_analytics.py <end_number> <score_difference> <has_hammer> <elo_difference>")

    elif len(sys.argv) == 2 and sys.argv[1] == "--train":
        analytics = CurlingAnalytics()
        analytics.run_complete_pipeline()

if __name__ == "__main__":
    main()