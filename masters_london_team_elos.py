import pandas as pd

def calculate_masters_london_team_elos():
    """Calculate team ELOs for Masters London teams using our calculated player ELOs."""

    # Load individual men's player ELOs
    player_elos_df = pd.read_csv('output/mens_individual_player_elos.csv')
    player_elos = dict(zip(player_elos_df['Player_Name'], player_elos_df['Final_ELO']))
    print(f"Loaded {len(player_elos)} individual men's player ELO ratings")

    # Load Masters London rosters
    rosters_df = pd.read_csv('data/Team Rosters - Masters London - Tier 1.csv')

    # Position weights: Skip 40%, Third 30%, Second 20%, Lead 10%
    weights = [0.40, 0.30, 0.20, 0.10]

    # Find where men's section starts (after the empty row)
    men_start_idx = rosters_df[rosters_df.iloc[:, 0] == 'MEN'].index[0] + 1
    men_teams = rosters_df.iloc[men_start_idx:].dropna(subset=['Skip']).copy()

    results = []
    print("\\nCalculating ELOs for Men's Teams:")
    print("=" * 60)

    for _, team in men_teams.iterrows():
        team_name = team.iloc[0]  # First column is team name
        skip = team['Skip'].strip() if pd.notna(team['Skip']) else None
        third = team['Third'].strip() if pd.notna(team['Third']) else None
        second = team['Second'].strip() if pd.notna(team['Second']) else None
        lead = team['Lead'].strip() if pd.notna(team['Lead']) else None

        # Build roster [skip, third, second, lead]
        roster = [skip, third, second, lead]

        # Calculate team ELO using position weights
        total_weight = 0
        weighted_elo = 0
        player_details = []

        positions = ['Skip', 'Third', 'Second', 'Lead']
        for i, player in enumerate(roster):
            if player and player != 'nan':
                # Clean player name (remove any special characters like (s) or (S))
                clean_player = player.replace(' (s)', '').replace(' (S)', '').strip()

                # Get player ELO (default 1500 if not found)
                player_elo = player_elos.get(clean_player, 1500)

                # Apply position weight
                weight = weights[i]
                weighted_elo += player_elo * weight
                total_weight += weight

                player_details.append(f"{positions[i]}: {clean_player} ({player_elo:.1f})")

                # Mark if player not found in our data
                if clean_player not in player_elos:
                    player_details[-1] += " *NOT FOUND*"

        team_elo = weighted_elo / total_weight if total_weight > 0 else 1500

        result = {
            'Team_Name': team_name,
            'Country': team['COUNTRY'],
            'Team_ELO': round(team_elo, 1),
            'Skip_Name': skip,
            'Skip_ELO': player_elos.get(skip.replace(' (s)', '').replace(' (S)', '').strip() if skip else '', 1500),
            'Third_Name': third,
            'Third_ELO': player_elos.get(third.replace(' (s)', '').replace(' (S)', '').strip() if third else '', 1500),
            'Second_Name': second,
            'Second_ELO': player_elos.get(second.replace(' (s)', '').replace(' (S)', '').strip() if second else '', 1500),
            'Lead_Name': lead,
            'Lead_ELO': player_elos.get(lead.replace(' (s)', '').replace(' (S)', '').strip() if lead else '', 1500)
        }

        results.append(result)

        # Print team details
        print(f"\\n{team_name} ({team['COUNTRY']}) - Team ELO: {team_elo:.1f}")
        for detail in player_details:
            print(f"  {detail}")

    # Create DataFrame and sort by ELO
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('Team_ELO', ascending=False).reset_index(drop=True)
    results_df['Rank'] = range(1, len(results_df) + 1)

    # Reorder columns
    column_order = ['Rank', 'Team_Name', 'Country', 'Team_ELO',
                   'Skip_Name', 'Skip_ELO', 'Third_Name', 'Third_ELO',
                   'Second_Name', 'Second_ELO', 'Lead_Name', 'Lead_ELO']
    results_df = results_df[column_order]

    # Save results
    output_file = 'output/masters_london_mens_team_elos.csv'
    results_df.to_csv(output_file, index=False)

    print(f"\\n\\n📊 MASTERS LONDON MEN'S TEAM RANKINGS")
    print("=" * 50)
    print(f"{'Rank':<4} {'Team':<15} {'Country':<12} {'Team ELO':<10}")
    print("-" * 50)

    for _, team in results_df.iterrows():
        print(f"{team['Rank']:<4} {team['Team_Name']:<15} {team['Country']:<12} {team['Team_ELO']:<10.1f}")

    print(f"\\n✓ Results saved to: {output_file}")
    print(f"\\nProcessed {len(results_df)} men's teams")

    # Check for women's data
    women_teams = rosters_df.iloc[:men_start_idx-2].dropna(subset=['Skip']).copy()
    if len(women_teams) > 0:
        print(f"\\nNote: Found {len(women_teams)} women's teams in roster.")
        print("Women's ELO calculations skipped (as requested - no women's ELO data available)")

    return results_df

if __name__ == "__main__":
    calculate_masters_london_team_elos()