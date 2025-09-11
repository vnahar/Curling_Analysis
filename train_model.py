"""
Train Curling Decision Tree Model
================================

This is the exact code used to train the curling_model.pkl file.
"""

import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
from pathlib import Path

def train_curling_model():
    """Train the decision tree model and save it."""
    print("Training curling decision tree model...")
    
    # Load the ML-ready dataset
    data_path = "output/unified_curling_dataset_20250911_022028.csv"
    df = pd.read_csv(data_path)
    
    # Define features and target
    feature_cols = ['End_Number', 'Score_Difference', 'Has_Hammer', 
                   'Team_ELO', 'Opponent_ELO', 'ELO_Difference']
    X = df[feature_cols]
    y = df['Won_Game']
    
    print(f"Dataset loaded: {X.shape[0]:,} samples, {X.shape[1]} features")
    print(f"Target distribution: {y.value_counts().to_dict()}")
    
    # Split the data (80/20 split with stratification)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.2, 
        random_state=42, 
        stratify=y  # Maintain 50/50 win/loss balance
    )
    
    print(f"Train set: {len(X_train):,} samples")
    print(f"Test set: {len(X_test):,} samples")
    
    # Create and train the decision tree
    model = DecisionTreeClassifier(
        max_depth=10,           # Prevent overfitting
        min_samples_split=50,   # Minimum samples to split a node
        min_samples_leaf=20,    # Minimum samples in leaf nodes
        random_state=42         # For reproducible results
    )
    
    # Train the model
    model.fit(X_train, y_train)
    
    print(f"Model trained successfully!")
    print(f"Tree depth: {model.tree_.max_depth}")
    print(f"Number of leaves: {model.tree_.n_leaves}")
    
    # Evaluate the model
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\\nModel Performance:")
    print(f"Accuracy: {accuracy:.1%}")
    
    # Feature importance
    print(f"\\nFeature Importance:")
    importances = model.feature_importances_
    for feature, importance in zip(feature_cols, importances):
        print(f"  {feature:<20}: {importance:.4f}")
    
    # Create output directory for all files
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    
    # Save the trained model to output directory
    model_path = output_dir / 'curling_model.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    print(f"\\n✅ Model saved as '{model_path}'")
    
    # Generate visualizations
    create_visualizations(model, feature_cols, X_test, y_test, y_pred, output_dir)
    
    print(f"📊 Final accuracy: {accuracy:.1%}")
    print(f"📁 All files saved to: {output_dir}/")
    
    return model


def create_visualizations(model, feature_cols, X_test, y_test, y_pred, output_dir):
    """Create and save all visualizations."""
    print("\\nCreating visualizations...")
    
    # 1. Decision Tree Visualization - Full Detail
    plt.figure(figsize=(25, 15))
    plot_tree(model, 
             feature_names=feature_cols,
             class_names=['Loss', 'Win'],
             filled=True,
             rounded=True,
             fontsize=12,
             max_depth=4)  # Show more depth for detail
    
    plt.title("Curling Win Prediction Decision Tree (Full)", fontsize=20, pad=30)
    plt.tight_layout()
    
    tree_path = output_dir / "decision_tree_full.png"
    plt.savefig(tree_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✓ Full decision tree saved: {tree_path}")
    plt.close()
    
    # 2. Simplified Tree (top 3 levels)
    plt.figure(figsize=(20, 12))
    plot_tree(model, 
             feature_names=feature_cols,
             class_names=['Loss', 'Win'],
             filled=True,
             rounded=True,
             fontsize=14,
             max_depth=3)
    
    plt.title("Curling Decision Tree - Top 3 Levels", fontsize=18, pad=20)
    plt.tight_layout()
    
    simple_tree_path = output_dir / "decision_tree_simple.png"
    plt.savefig(simple_tree_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✓ Simplified decision tree saved: {simple_tree_path}")
    plt.close()
    
    # 3. Feature Importance Chart
    importances = model.feature_importances_
    
    plt.figure(figsize=(12, 8))
    bars = plt.bar(range(len(importances)), importances, 
                   color=['#2E86C1', '#28B463', '#F39C12', '#E74C3C', '#8E44AD', '#17A2B8'])
    
    plt.xlabel('Features', fontsize=14, fontweight='bold')
    plt.ylabel('Importance', fontsize=14, fontweight='bold')
    plt.title('Feature Importance in Curling Win Prediction', fontsize=16, fontweight='bold', pad=20)
    plt.xticks(range(len(importances)), feature_cols, rotation=45, ha='right', fontsize=12)
    
    # Add value labels on bars
    for i, (bar, importance) in enumerate(zip(bars, importances)):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{importance:.3f}\\n({importance:.1%})', 
                ha='center', va='bottom', fontweight='bold', fontsize=11)
    
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    importance_path = output_dir / "feature_importance.png"
    plt.savefig(importance_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✓ Feature importance chart saved: {importance_path}")
    plt.close()
    
    # 4. Export Tree Rules
    tree_rules = export_text(model, feature_names=feature_cols)
    
    rules_path = output_dir / "decision_tree_rules.txt"
    with open(rules_path, 'w') as f:
        f.write("Curling Win Prediction Decision Tree Rules\\n")
        f.write("=" * 50 + "\\n\\n")
        f.write(f"Model Performance:\\n")
        f.write(f"- Accuracy: {accuracy_score(y_test, y_pred):.1%}\\n")
        f.write(f"- Tree Depth: {model.tree_.max_depth}\\n")
        f.write(f"- Number of Leaves: {model.tree_.n_leaves}\\n\\n")
        f.write("Feature Importance Rankings:\\n")
        feature_importance = list(zip(feature_cols, importances))
        feature_importance.sort(key=lambda x: x[1], reverse=True)
        for i, (feature, importance) in enumerate(feature_importance, 1):
            f.write(f"{i}. {feature:<20}: {importance:.4f} ({importance:.1%})\\n")
        f.write(f"\\n\\nDetailed Classification Report:\\n")
        f.write(classification_report(y_test, y_pred, target_names=['Loss', 'Win']))
        f.write(f"\\n\\n{'='*50}\\n")
        f.write("DECISION TREE RULES\\n")
        f.write(f"{'='*50}\\n\\n")
        f.write(tree_rules)
    
    print(f"✓ Decision tree rules saved: {rules_path}")
    print(f"\\n🎯 All visualizations created successfully!")


if __name__ == "__main__":
    train_curling_model()