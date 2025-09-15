"""
Check Team Structure in Curling Data
===================================

Examine the team roster data to see how many players each team has.
"""

import pandas as pd

def check_team_structure():
    """Check the structure of teams in the curling data."""
    
    print("Loading team data...")
    teams_df = pd.read_excel('data/Curling Data.xlsx', sheet_name='MensTeams')
    
    print(f"Total teams in data: {len(teams_df)}")
    
    # Check column names
    print(f"\nColumn names:")
    for col in teams_df.columns:
        print(f"  - {col}")
    
    # Look at a few sample teams
    print(f"\nFirst 5 teams structure:")
    sample_teams = teams_df.head(5)
    
    # Check which player columns exist
    player_columns = [col for col in teams_df.columns if 'player_' in col.lower()]
    print(f"\nPlayer position columns found: {len(player_columns)}")
    for col in player_columns:
        print(f"  - {col}")
    
    print(f"\nSample team rosters:")
    for _, team in sample_teams.iterrows():
        team_name = team.get('team_name', 'Unknown')
        print(f"\n{team_name}:")
        
        for col in player_columns:
            player = team.get(col)
            if pd.notna(player) and str(player).strip():
                position = col.replace('player_', '').title()
                print(f"  {position}: {player}")
    
    # Count how many players each team has
    print(f"\nAnalyzing team sizes...")
    team_sizes = []
    
    for _, team in teams_df.iterrows():
        player_count = 0
        for col in player_columns:
            player = team.get(col)
            if pd.notna(player) and str(player).strip() and str(player) != 'nan':
                player_count += 1
        team_sizes.append(player_count)
    
    # Summary statistics
    team_sizes_series = pd.Series(team_sizes)
    print(f"\nTeam Size Distribution:")
    size_counts = team_sizes_series.value_counts().sort_index()
    
    for size, count in size_counts.items():
        percentage = count / len(teams_df) * 100
        print(f"  {size} players: {count:4d} teams ({percentage:5.1f}%)")
    
    print(f"\nAverage team size: {team_sizes_series.mean():.2f} players")
    print(f"Most common team size: {team_sizes_series.mode().values[0]} players")
    
    # Check if teams have empty positions
    print(f"\nChecking for empty positions...")
    for col in player_columns:
        non_empty = teams_df[col].notna() & (teams_df[col].astype(str) != 'nan') & (teams_df[col].astype(str).str.strip() != '')
        empty_count = len(teams_df) - non_empty.sum()
        if empty_count > 0:
            print(f"  {col}: {empty_count} teams have empty/missing values")

if __name__ == "__main__":
    check_team_structure()