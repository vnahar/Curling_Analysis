"""
Extract ELO Ratings from Unified Dataset
======================================

Extract and export all unique team ELO ratings to a CSV file.
"""

import pandas as pd
from pathlib import Path

def extract_elo_ratings():
    """Extract all unique ELO ratings and export to CSV."""
    print("Extracting ELO ratings from unified dataset...")
    
    # Load the unified dataset
    data_path = "output/unified_curling_dataset_20250911_022028.csv"
    df = pd.read_csv(data_path)
    
    print(f"Loaded {len(df):,} records")
    
    # Extract team ELOs with their names
    team_a_data = df[['Team_Name', 'Team_ELO']].copy()
    team_a_data.columns = ['Team_Name', 'ELO_Rating']
    
    team_b_data = df[['Opponent_Name', 'Opponent_ELO']].copy() 
    team_b_data.columns = ['Team_Name', 'ELO_Rating']
    
    # Combine both team datasets
    all_teams = pd.concat([team_a_data, team_b_data], ignore_index=True)
    
    # Get unique team-ELO combinations (since ELO changes over time)
    print("Processing team ELO combinations...")
    
    # Get final ELO rating for each team (most recent)
    final_elos = all_teams.groupby('Team_Name').agg({
        'ELO_Rating': ['first', 'last', 'mean', 'min', 'max', 'count']
    }).round(1)
    
    # Flatten column names
    final_elos.columns = ['First_ELO', 'Final_ELO', 'Average_ELO', 'Min_ELO', 'Max_ELO', 'Games_Count']
    final_elos = final_elos.reset_index()
    
    # Sort by final ELO rating (highest to lowest)
    final_elos = final_elos.sort_values('Final_ELO', ascending=False)
    
    # Add ranking
    final_elos.insert(0, 'Rank', range(1, len(final_elos) + 1))
    
    # Calculate ELO range and volatility
    final_elos['ELO_Range'] = final_elos['Max_ELO'] - final_elos['Min_ELO']
    
    # Create output directory
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    
    # Save to CSV
    elo_path = output_dir / "team_elo_ratings.csv"
    final_elos.to_csv(elo_path, index=False)
    
    print(f"✓ Team ELO ratings saved: {elo_path}")
    
    # Create summary statistics
    summary_path = output_dir / "elo_summary_stats.txt"
    with open(summary_path, 'w') as f:
        f.write("CURLING TEAM ELO RATINGS SUMMARY\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"Total Teams: {len(final_elos)}\n")
        f.write(f"Games Analyzed: {final_elos['Games_Count'].sum() // 2:,}\n\n")  # Divide by 2 since each game counts twice
        
        f.write("ELO Statistics:\n")
        f.write(f"  Highest ELO: {final_elos['Final_ELO'].max():.1f} ({final_elos.loc[final_elos['Final_ELO'].idxmax(), 'Team_Name']})\n")
        f.write(f"  Lowest ELO:  {final_elos['Final_ELO'].min():.1f} ({final_elos.loc[final_elos['Final_ELO'].idxmin(), 'Team_Name']})\n")
        f.write(f"  Average ELO: {final_elos['Final_ELO'].mean():.1f}\n")
        f.write(f"  ELO Range:   {final_elos['Final_ELO'].max() - final_elos['Final_ELO'].min():.1f} points\n\n")
        
        f.write("Top 10 Teams by Final ELO:\n")
        for i, row in final_elos.head(10).iterrows():
            f.write(f"  {row['Rank']:2d}. {row['Team_Name']:<15} - {row['Final_ELO']:6.1f} ELO ({row['Games_Count']} games)\n")
        
        f.write(f"\nBottom 5 Teams by Final ELO:\n")
        for i, row in final_elos.tail(5).iterrows():
            f.write(f"  {row['Rank']:2d}. {row['Team_Name']:<15} - {row['Final_ELO']:6.1f} ELO ({row['Games_Count']} games)\n")
        
        f.write(f"\nMost Volatile Teams (Highest ELO Range):\n")
        volatile_teams = final_elos.nlargest(5, 'ELO_Range')
        for i, row in volatile_teams.iterrows():
            f.write(f"  {row['Team_Name']:<15} - Range: {row['ELO_Range']:5.1f} ({row['Min_ELO']:.1f} to {row['Max_ELO']:.1f})\n")
    
    print(f"✓ ELO summary statistics saved: {summary_path}")
    
    # Display key results
    print(f"\n📊 ELO RATINGS SUMMARY")
    print(f"=" * 30)
    print(f"Teams analyzed: {len(final_elos)}")
    print(f"Highest ELO: {final_elos['Final_ELO'].max():.1f} ({final_elos.loc[final_elos['Final_ELO'].idxmax(), 'Team_Name']})")
    print(f"Lowest ELO:  {final_elos['Final_ELO'].min():.1f} ({final_elos.loc[final_elos['Final_ELO'].idxmin(), 'Team_Name']})")
    print(f"Average ELO: {final_elos['Final_ELO'].mean():.1f}")
    
    print(f"\n🏆 TOP 5 TEAMS:")
    for i, row in final_elos.head(5).iterrows():
        print(f"  {row['Rank']}. {row['Team_Name']} - {row['Final_ELO']:.1f} ELO")
    
    return final_elos

if __name__ == "__main__":
    extract_elo_ratings()