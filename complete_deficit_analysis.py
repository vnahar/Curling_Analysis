"""
Complete Deficit Analysis for Curling Games
==========================================

Analyzes comeback scenarios where teams are behind by 1-10 points.
Tracks success rates by end number, deficit size, and hammer status.
"""

import pandas as pd
import argparse
from typing import Tuple, Dict, Any


def to_numeric_safe(value: Any) -> int:
    """Safely convert a value to integer, returning 0 on failure."""
    try:
        result = pd.to_numeric(value, errors='coerce')
        return 0 if pd.isna(result) else int(result)
    except (ValueError, TypeError):
        return 0


def determine_hammer_holder(game: pd.Series) -> Tuple[str, bool]:
    """
    Determine which team has the hammer and return hammer tracking info.
    
    Args:
        game: Game row from DataFrame
        
    Returns:
        Tuple of (hammer_team_id, team_a_has_hammer)
    """
    if pd.isna(game.get('hammer_team')):
        return None, False
        
    hammer_id = (game['team_a_id'] if game['hammer_team'] == game['team_a_name'] 
                 else game['team_b_id'])
    team_a_has_hammer = (hammer_id == game['team_a_id'])
    
    return hammer_id, team_a_has_hammer


def update_hammer_status(team_a_has_hammer: bool, end_num: int, 
                        game: pd.Series) -> bool:
    """
    Update hammer status based on who scored in the previous end.
    
    Args:
        team_a_has_hammer: Current hammer status
        end_num: Current end number
        game: Game row data
        
    Returns:
        Updated hammer status for team A
    """
    if end_num <= 1:
        return team_a_has_hammer
        
    prev_end_a = to_numeric_safe(game.get(f'end{end_num-1}_team_a_score'))
    prev_end_b = to_numeric_safe(game.get(f'end{end_num-1}_team_b_score'))
    
    if prev_end_a > 0:
        return False  # Team A scored, loses hammer
    elif prev_end_b > 0:
        return True   # Team B scored, Team A gets hammer
    else:
        return team_a_has_hammer  # Blank end, hammer unchanged


def create_deficit_scenario(end_num: int, deficit: int, team_a_has_hammer: bool,
                           team_won: bool) -> Dict[str, Any]:
    """
    Create a deficit scenario record.
    
    Args:
        end_num: End number (1-10)
        deficit: Points behind
        team_a_has_hammer: Whether trailing team has hammer
        team_won: Whether trailing team ultimately won
        
    Returns:
        Dictionary representing the scenario
    """
    return {
        'End_Number': end_num,
        'Deficit': deficit,
        'Down_By': deficit,
        'Has_Hammer': 'Yes' if team_a_has_hammer else 'No',
        'Won_Game': team_won
    }


def process_game_scenarios(game: pd.Series) -> list:
    """
    Process a single game and extract all deficit scenarios.
    
    Args:
        game: Single game row from DataFrame
        
    Returns:
        List of deficit scenario dictionaries
    """
    scenarios = []
    
    # Skip games with missing critical data
    if pd.isna(game.get('winner_id')) or pd.isna(game.get('hammer_team')):
        return scenarios
    
    hammer_id, team_a_has_hammer = determine_hammer_holder(game)
    if hammer_id is None:
        return scenarios
    
    score_a = score_b = 0
    
    # Process each end
    for end_num in range(1, 11):
        end_a_col = f'end{end_num}_team_a_score'
        end_b_col = f'end{end_num}_team_b_score'
        
        # Check if end data exists
        if end_a_col not in game.index or pd.isna(game[end_a_col]):
            break
            
        end_a_score = to_numeric_safe(game[end_a_col])
        end_b_score = to_numeric_safe(game[end_b_col])
        
        # Skip invalid ends (both teams scored)
        if end_a_score > 0 and end_b_score > 0:
            break
        
        # Update hammer status based on previous end
        team_a_has_hammer = update_hammer_status(team_a_has_hammer, end_num, game)
        
        # Update cumulative scores
        score_a += end_a_score
        score_b += end_b_score
        score_diff = score_a - score_b
        
        # Record deficit scenarios
        deficit = abs(score_diff)
        if deficit > 0 and deficit <= 10:
            if score_diff < 0:  # Team A is behind
                scenarios.append(create_deficit_scenario(
                    end_num, deficit, team_a_has_hammer,
                    game['winner_id'] == game['team_a_id']
                ))
            elif score_diff > 0:  # Team B is behind
                scenarios.append(create_deficit_scenario(
                    end_num, deficit, not team_a_has_hammer,
                    game['winner_id'] == game['team_b_id']
                ))
    
    return scenarios


def analyze_all_deficit_scenarios() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Analyze all deficit scenarios from curling game data.
    
    Returns:
        Tuple of (detailed_scenarios_df, summary_statistics_df)
    """
    print("Loading curling game data...")
    df = pd.read_excel('Curling Data.xlsx', sheet_name='MensGameLogs')
    
    print(f"Processing {len(df)} games...")
    all_scenarios = []
    
    # Process each game
    for _, game in df.iterrows():
        game_scenarios = process_game_scenarios(game)
        all_scenarios.extend(game_scenarios)
    
    # Create detailed DataFrame
    detailed_df = pd.DataFrame(all_scenarios)
    
    if detailed_df.empty:
        print("No scenarios found!")
        return detailed_df, pd.DataFrame()
    
    # Generate summary statistics
    summary = detailed_df.groupby(['End_Number', 'Deficit', 'Has_Hammer', 'Down_By']).agg({
        'Won_Game': ['count', 'sum', 'mean']
    }).round(3)
    
    summary.columns = ['Sample_Size', 'Wins', 'Win_Percentage']
    summary = summary.reset_index()
    summary['Win_Percentage'] = (summary['Win_Percentage'] * 100).round(1)
    summary = summary.sort_values(['End_Number', 'Deficit', 'Has_Hammer'])
    
    # Save results
    detailed_df.to_csv('complete_deficit_scenarios.csv', index=False)
    summary.to_csv('complete_comeback_summary.csv', index=False)
    
    print(f"✓ Processed {len(detailed_df)} deficit scenarios")
    print(f"✓ Generated {len(summary)} unique scenario types")
    
    return detailed_df, summary


def get_scenario_stats(detailed_df: pd.DataFrame, end_num: int = None, 
                      deficit: int = None, has_hammer: str = None) -> Dict[str, Any]:
    """
    Get statistics for specific scenario parameters.
    
    Args:
        detailed_df: DataFrame with all scenarios
        end_num: Filter by end number (optional)
        deficit: Filter by deficit size (optional)  
        has_hammer: Filter by hammer status 'Yes'/'No' (optional)
        
    Returns:
        Dictionary with scenario statistics
    """
    filtered = detailed_df.copy()
    
    if end_num is not None:
        filtered = filtered[filtered['End_Number'] == end_num]
    if deficit is not None:
        filtered = filtered[filtered['Deficit'] == deficit]
    if has_hammer is not None:
        filtered = filtered[filtered['Has_Hammer'] == has_hammer]
    
    if filtered.empty:
        return {'scenarios': 0, 'wins': 0, 'success_rate': 0.0}
    
    scenarios = len(filtered)
    wins = filtered['Won_Game'].sum()
    success_rate = wins / scenarios * 100 if scenarios > 0 else 0.0
    
    return {
        'scenarios': scenarios,
        'wins': wins,
        'success_rate': success_rate
    }


def print_scenario_analysis(detailed_df: pd.DataFrame):
    """Print comprehensive scenario analysis."""
    print("\n" + "="*60)
    print("DEFICIT SCENARIO ANALYSIS")
    print("="*60)
    
    # Overall statistics
    with_hammer = detailed_df[detailed_df['Has_Hammer'] == 'Yes']
    without_hammer = detailed_df[detailed_df['Has_Hammer'] == 'No']
    
    print(f"Total scenarios: {len(detailed_df):,}")
    print(f"With hammer: {len(with_hammer):,} scenarios ({with_hammer['Won_Game'].mean():.1%} success rate)")
    print(f"Without hammer: {len(without_hammer):,} scenarios ({without_hammer['Won_Game'].mean():.1%} success rate)")
    
    # Success rate by deficit size
    print(f"\nSuccess rate by deficit size:")
    for deficit in sorted(detailed_df['Deficit'].unique()):
        stats = get_scenario_stats(detailed_df, deficit=deficit)
        print(f"  {deficit} point(s): {stats['success_rate']:.1f}% ({stats['scenarios']} scenarios)")
    
    # Critical late-game scenarios
    print(f"\nLate-game scenarios (Ends 8-10):")
    late_game = detailed_df[detailed_df['End_Number'].isin([8, 9, 10])]
    if not late_game.empty:
        print(f"  Total: {len(late_game)} scenarios, {late_game['Won_Game'].mean():.1%} success rate")
        
        for end in [8, 9, 10]:
            end_stats = get_scenario_stats(late_game, end_num=end)
            if end_stats['scenarios'] > 0:
                print(f"  End {end}: {end_stats['success_rate']:.1f}% ({end_stats['scenarios']} scenarios)")


def main():
    """Main execution function with command line interface."""
    parser = argparse.ArgumentParser(description='Analyze curling deficit comeback scenarios')
    parser.add_argument('--end', '-e', type=int, help='Filter by specific end number')
    parser.add_argument('--deficit', '-d', type=int, help='Filter by specific deficit size')
    parser.add_argument('--hammer', choices=['Yes', 'No'], help='Filter by hammer status')
    parser.add_argument('--detailed', action='store_true', help='Show detailed analysis')
    
    args = parser.parse_args()
    
    # Analyze all scenarios
    detailed_df, summary_table = analyze_all_deficit_scenarios()
    
    if detailed_df.empty:
        print("No scenarios found in the data.")
        return
    
    # Show filtered results if requested
    if args.end or args.deficit or args.hammer:
        stats = get_scenario_stats(detailed_df, args.end, args.deficit, args.hammer)
        
        conditions = []
        if args.end:
            conditions.append(f"End {args.end}")
        if args.deficit:
            conditions.append(f"{args.deficit} point deficit")
        if args.hammer:
            conditions.append(f"{'with' if args.hammer == 'Yes' else 'without'} hammer")
        
        condition_str = ", ".join(conditions)
        print(f"\nFiltered results ({condition_str}):")
        print(f"  Scenarios: {stats['scenarios']}")
        print(f"  Wins: {stats['wins']}")
        print(f"  Success Rate: {stats['success_rate']:.1f}%")
    
    # Show detailed analysis
    if args.detailed or not any([args.end, args.deficit, args.hammer]):
        print_scenario_analysis(detailed_df)


if __name__ == "__main__":
    main()