#!/usr/bin/env python3
"""
Extract Poisson regression model from pickle file to JSON format.
This script converts the sklearn PoissonRegressor model to a JSON file
containing only the coefficients and metadata, making it AWS Lambda compatible.
"""

import pickle
import json
import sys
from pathlib import Path


def extract_model_to_json(pkl_path, json_path):
    """
    Extract Poisson model coefficients from pickle file to JSON.

    Args:
        pkl_path: Path to input .pkl file
        json_path: Path to output .json file
    """
    print(f"Loading model from: {pkl_path}")

    # Load pickle file
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)

    # Handle different pickle formats
    if isinstance(data, dict):
        model = data.get('model')
        features = data.get('features', ['Has_Hammer', 'Score_Difference', 'End_Number', 'ELO_Difference'])
        metrics = data.get('metrics', {})
    else:
        # Assume data is the model itself
        model = data
        features = ['Has_Hammer', 'Score_Difference', 'End_Number', 'ELO_Difference']
        metrics = {}

    print(f"Model type: {type(model).__name__}")
    print(f"Intercept: {model.intercept_}")
    print(f"Coefficients: {model.coef_}")

    # Create JSON structure
    json_data = {
        "model_type": "PoissonRegressor",
        "intercept": float(model.intercept_),
        "coefficients": {
            feature_name: float(coef)
            for feature_name, coef in zip(features, model.coef_)
        },
        "features": features,
        "elo_scaling_factor": 100.0,
        "metadata": {
            k: float(v) if isinstance(v, (int, float)) else v
            for k, v in metrics.items()
        }
    }

    # Save to JSON
    with open(json_path, 'w') as f:
        json.dump(json_data, f, indent=2)

    print(f"\nSuccessfully converted to: {json_path}")
    print(f"\nJSON contents:")
    print(json.dumps(json_data, indent=2))

    return json_data


def main():
    """Main function to convert poisson_model_10_17_25.pkl to JSON."""

    # Define paths
    models_dir = Path(__file__).parent / "models"
    pkl_file = models_dir / "poisson_model_10_17_25.pkl"
    json_file = models_dir / "poisson_model_10_17_25.json"

    # Check if pkl file exists
    if not pkl_file.exists():
        print(f"Error: File not found: {pkl_file}")
        sys.exit(1)

    # Extract to JSON
    try:
        extract_model_to_json(pkl_file, json_file)
        print("\n" + "="*60)
        print("Conversion complete!")
        print("="*60)
    except Exception as e:
        print(f"Error during conversion: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
