import pandas as pd

def analyze_all_deficit_scenarios():
    df = pd.read_excel('Curling Data.xlsx', sheet_name='MensGameLogs')
    scenarios = []
    
    for _, game in df.iterrows():
        if pd.isna(game.get('winner_id')) or pd.isna(game.get('hammer_team')):
            continue
            
        hammer_id = game['team_a_id'] if game['hammer_team'] == game['team_a_name'] else game['team_b_id']
        team_a_has_hammer = (hammer_id == game['team_a_id'])
        score_a, score_b = 0, 0
        
        for end_num in range(1, 11):
            end_a_col, end_b_col = f'end{end_num}_team_a_score', f'end{end_num}_team_b_score'
            if end_a_col not in game.index or pd.isna(game[end_a_col]):
                break
                
            end_a_score = pd.to_numeric(game[end_a_col], errors='coerce') or 0
            end_b_score = pd.to_numeric(game[end_b_col], errors='coerce') or 0
            if end_a_score > 0 and end_b_score > 0:
                break
            
            if end_num > 1:
                prev_end_a = pd.to_numeric(game[f'end{end_num-1}_team_a_score'], errors='coerce') or 0
                prev_end_b = pd.to_numeric(game[f'end{end_num-1}_team_b_score'], errors='coerce') or 0
                if prev_end_a > 0:
                    team_a_has_hammer = False
                elif prev_end_b > 0:
                    team_a_has_hammer = True
                
            score_a += end_a_score
            score_b += end_b_score
            score_diff = score_a - score_b
            
            if score_diff < 0:
                deficit = abs(score_diff)
                if deficit <= 10:
                    scenarios.append({
                        'End_Number': end_num,
                        'Deficit': deficit,
                        'Down_By': deficit,
                        'Has_Hammer': 'Yes' if team_a_has_hammer else 'No',
                        'Won_Game': game['winner_id'] == game['team_a_id']
                    })
            elif score_diff > 0:
                deficit = abs(score_diff)
                if deficit <= 10:
                    scenarios.append({
                        'End_Number': end_num,
                        'Deficit': deficit,
                        'Down_By': deficit,
                        'Has_Hammer': 'Yes' if not team_a_has_hammer else 'No',
                        'Won_Game': game['winner_id'] == game['team_b_id']
                    })
    
    df = pd.DataFrame(scenarios)
    summary = df.groupby(['End_Number', 'Deficit', 'Has_Hammer', 'Down_By']).agg({
        'Won_Game': ['count', 'sum', 'mean']
    }).round(3)
    summary.columns = ['Sample_Size', 'Wins', 'Win_Percentage']
    summary = summary.reset_index()
    summary['Win_Percentage'] = (summary['Win_Percentage'] * 100).round(1)
    summary = summary.sort_values(['End_Number', 'Deficit', 'Has_Hammer'])
    
    df.to_csv('complete_deficit_scenarios.csv', index=False)
    summary.to_csv('complete_comeback_summary.csv', index=False)
    return df, summary

def main():
    detailed_df, summary_table = analyze_all_deficit_scenarios()
    with_hammer = detailed_df[detailed_df['Has_Hammer'] == 'Yes']
    without_hammer = detailed_df[detailed_df['Has_Hammer'] == 'No']
    print(f"With hammer: {len(with_hammer):,} scenarios ({with_hammer['Won_Game'].mean():.1%} success rate)")
    print(f"Without hammer: {len(without_hammer):,} scenarios ({without_hammer['Won_Game'].mean():.1%} success rate)")

if __name__ == "__main__":
    main()