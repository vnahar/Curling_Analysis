import pandas as pd
import argparse

SHEET = "MensGameLogs"
INPUT_XLSX = "Curling Data.xlsx"
SCENARIOS_CSV = "team_comeback_scenarios.csv"
SUMMARY_CSV = "team_comeback_summary.csv"

def to_int(x):
    """Safely convert a value to an integer, returning 0 on failure."""
    v = pd.to_numeric(x, errors="coerce")
    return 0 if pd.isna(v) else int(v)

def process_game(g):
    """Generates comeback scenarios for a single game row."""
    if pd.isna(g.get("winner_id")) or pd.isna(g.get("hammer_team")):
        return []

    team_a_has_hammer = (g["team_a_id"] == (g["team_a_id"] if g["hammer_team"] == g["team_a_name"] else g["team_b_id"]))
    final_a, final_b = to_int(g.get("total_team_a")), to_int(g.get("total_team_b"))
    score_a = score_b = 0
    scenarios = []

    for end_num in range(1, 11):
        end_a, end_b = to_int(g.get(f"end{end_num}_team_a_score")), to_int(g.get(f"end{end_num}_team_b_score"))
        if end_a == end_b and (end_a != 0): continue # Bad row

        if end_num > 1:
            prev_a, prev_b = to_int(g.get(f"end{end_num-1}_team_a_score")), to_int(g.get(f"end{end_num-1}_team_b_score"))
            if prev_a > 0: team_a_has_hammer = False
            elif prev_b > 0: team_a_has_hammer = True

        score_a += end_a
        score_b += end_b
        diff = score_a - score_b
        
        if diff != 0 and abs(diff) <= 10:
            trailing_team_a = (diff < 0)
            trailing_id = g["team_a_id"] if trailing_team_a else g["team_b_id"]
            
            scenarios.append({
                "GameID": g["game_id"],
                "TeamID": trailing_id,
                "TeamName": g["team_a_name"] if trailing_team_a else g["team_b_name"],
                "End_Number": end_num,
                "Deficit": abs(diff),
                "Has_Hammer": "Yes" if (team_a_has_hammer == trailing_team_a) else "No",
                "Won_Game": (g["winner_id"] == trailing_id),
            })
    return scenarios

# --- Main Logic ---
def analyze_team_comebacks():
    """Reads data, analyzes comebacks, and saves results."""
    df = pd.read_excel(INPUT_XLSX, sheet_name=SHEET)
    
    all_scenarios = []
    df.apply(lambda g: all_scenarios.extend(process_game(g)), axis=1)
    
    detailed = pd.DataFrame(all_scenarios)
    detailed.to_csv(SCENARIOS_CSV, index=False)

    summary = detailed.groupby(["TeamName", "End_Number", "Deficit", "Has_Hammer"]).agg(
        Sample_Size=("Won_Game", "count"),
        Wins=("Won_Game", "sum"),
        Win_Percentage=("Won_Game", "mean")
    ).reset_index()
    summary["Win_Percentage"] = (summary["Win_Percentage"] * 100).round(1)
    summary.to_csv(SUMMARY_CSV, index=False)
    
    return detailed, summary

def query_team_comeback(detailed_df, **kwargs):
    """Query comeback scenarios with optional filters."""
    filtered = detailed_df.copy()
    for key, value in kwargs.items():
        if value is not None:
            filtered = filtered[filtered[key] == value]
            
    if filtered.empty:
        return filtered, None
        
    total_scenarios = len(filtered)
    wins = filtered['Won_Game'].sum()
    win_rate = round((wins / total_scenarios * 100) if total_scenarios > 0 else 0, 1)
    
    return filtered, {'team': kwargs['TeamName'], 'scenarios': total_scenarios, 'wins': wins, 'win_percentage': win_rate}

def print_query_result(summary, team_name, end=None, deficit=None, hammer=None):
    """Pretty prints query results."""
    conditions = [f"End {end}"] if end is not None else []
    conditions += [f"down {deficit} point{'s' if deficit != 1 else ''}"] if deficit is not None else []
    conditions += [f"{'with' if hammer == 'Yes' else 'without'} hammer"] if hammer is not None else []
    condition_str = ", ".join(conditions) if conditions else "all scenarios"
    
    print(f"\n{team_name} comeback results ({condition_str}):")
    if summary:
        print(f"  Scenarios: {summary['scenarios']}")
        print(f"  Wins: {summary['wins']}")
        print(f"  Win Rate: {summary['win_percentage']}%")
    else:
        print("  No data found")

def main():
    parser = argparse.ArgumentParser(description='Query curling team comeback scenarios')
    parser.add_argument('--team', '-t', type=str, help='Team name to query', required=True)
    parser.add_argument('--end', '-e', type=int, help='End number (1-10)')
    parser.add_argument('--deficit', '-d', type=int, help='Points behind (1-10)')
    parser.add_argument('--hammer', '--has-hammer', choices=['Yes', 'No'], help='Has hammer (Yes/No)')
    args = parser.parse_args()
    
    detailed, _ = analyze_team_comebacks()
    
    filtered, result = query_team_comeback(
        detailed, 
        TeamName=args.team, 
        End_Number=args.end, 
        Deficit=args.deficit, 
        Has_Hammer=args.hammer
    )
    
    print_query_result(result, args.team, args.end, args.deficit, args.hammer)

if __name__ == "__main__":
    main()