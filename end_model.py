import json
from pathlib import Path
import logging
from typing import Dict, Tuple

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


class CurlingEndPredictor:
    def __init__(self, model_path: str = "models/end_model.json"):
        self.model_path = Path(model_path)
        self._lookup_table = None
        self._load_model()

    def _load_model(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")

        logger.info(f"Loading lookup table from {self.model_path}")
        with open(self.model_path, 'r') as f:
            self._lookup_table = json.load(f)
        logger.info(f"Loaded {len(self._lookup_table):,} pre-computed scenarios")

    def predict_expected_score(self, end_number: int, score_difference: int,
                               elo_difference: float, has_hammer: bool) -> float:
        elo_rounded = max(-300, min(300, round(elo_difference / 10) * 10))
        score_diff_clamped = max(-15, min(15, score_difference))
        state_key = f'{end_number}_{score_diff_clamped}_{elo_rounded}'

        if state_key not in self._lookup_table:
            raise ValueError(f"State not found: {state_key}")

        _, _, expected = self._lookup_table[state_key]
        return expected[0] if has_hammer else expected[1]

    def predict_probabilities(self, end_number: int, score_difference: int,
                              elo_difference: float, has_hammer: bool) -> Tuple[float, Dict[str, float]]:
        elo_rounded = max(-300, min(300, round(elo_difference / 10) * 10))
        score_diff_clamped = max(-15, min(15, score_difference))
        state_key = f'{end_number}_{score_diff_clamped}_{elo_rounded}'

        if state_key not in self._lookup_table:
            raise ValueError(f"State not found: {state_key}")

        probs_hammer, probs_no_hammer, expected = self._lookup_table[state_key]

        if has_hammer:
            return expected[0], probs_hammer
        else:
            return expected[1], probs_no_hammer


def main():
    import sys
    end, diff, hammer, elo = map(int, sys.argv[1:])
    predictor = CurlingEndPredictor()
    expected, probs = predictor.predict_probabilities(end, diff, elo, bool(hammer))
    logger.info(f"End {end}, diff {diff}, hammer {hammer}: Expected={expected:.3f}, "
                f"P(0)={probs['0']:.1%}, P(1)={probs['1']:.1%}, P(2)={probs['2']:.1%}, "
                f"P(3)={probs['3']:.1%}, P(4)={probs['4']:.1%}, P(5+)={probs['5+']:.1%}")


if __name__ == "__main__":
    main()
