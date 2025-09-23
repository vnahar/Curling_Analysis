import pandas as pd
from pathlib import Path
import sys
sys.path.append('.')
from elo_calculator import CurlingLeagueELO

def load_and_simulate_womens_games():
    print("Loading women's curling data...")
    games_df = pd.read_excel('data/Curling Data.xlsx', sheet_name='WomansGameLogs')
    teams_df = pd.read_excel('data/Curling Data.xlsx', sheet_name='WomansTeams')

    rosters = {team.get('team_name'): [team.get('player_skip'), team.get('player_third'), team.get('player_second'), team.get('player_lead')] for _, team in teams_df.iterrows() if pd.notna(team.get('team_name'))}
    elo_system = CurlingLeagueELO()

    print(f"Simulating {len(games_df)} women's games...")
    games_processed = 0

    for _, game in games_df.iterrows():
        team_a_roster, team_b_roster = rosters.get(game.get('team_a_name')), rosters.get(game.get('team_b_name'))
        if team_a_roster and team_b_roster:
            score_a, score_b = game.get('team_a_score', 0), game.get('team_b_score', 0)
            elo_system.add_game_result(team_a_roster, team_b_roster, None if score_a == score_b else score_a > score_b, score_a == score_b)
            games_processed += 1
            if games_processed % 500 == 0: print(f"Processed {games_processed} games...")

    print(f"✓ Women's simulation complete! Processed {games_processed} games")
    return elo_system, rosters

def export_womens_player_and_team_elos():
    elo_system, rosters = load_and_simulate_womens_games()
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)

    print("Exporting individual women's player ELOs...")
    sorted_players = sorted(elo_system.player_elos.items(), key=lambda x: x[1], reverse=True)
    player_data = []
    for i, (player_name, elo_rating) in enumerate(sorted_players, 1):
        stats = elo_system.get_player_stats(player_name)
        player_record = {
            'Player_Name': player_name,
            'Final_ELO': round(elo_rating, 1),
            'Rank': i,
            'Games': stats['games'],
            'Wins': stats['wins'],
            'Losses': stats['losses'],
            'Win_Rate': round(stats['win_rate'], 1)
        }
        player_data.append(player_record)

    players_df = pd.DataFrame(player_data)[['Rank', 'Player_Name', 'Final_ELO', 'Games', 'Wins', 'Losses', 'Win_Rate']].rename(columns={'Games': 'Games_Played'})
    players_df.to_csv(output_dir / "womens_individual_player_elos.csv", index=False)
    print(f"✓ Women's individual player ELOs saved: {output_dir / 'womens_individual_player_elos.csv'}")

    print("Calculating women's team ELOs...")
    positions = ['Skip', 'Third', 'Second', 'Lead']
    team_data = []
    for team_name, roster in rosters.items():
        team_elo = elo_system.get_team_elo(roster)
        team_record = {'Team_Name': team_name, 'Team_ELO': round(team_elo, 1)}
        for i, player in enumerate(roster):
            pos = positions[i] if i < len(positions) else f"Player_{i+1}"
            if player and str(player) != 'nan':
                team_record[f'{pos}_Name'] = player
                team_record[f'{pos}_ELO'] = round(elo_system.player_elos.get(player, 1500), 1)
            else:
                team_record[f'{pos}_Name'] = team_record[f'{pos}_ELO'] = None
        team_data.append(team_record)

    team_data.sort(key=lambda x: x['Team_ELO'], reverse=True)
    for i, team in enumerate(team_data, 1): team['Rank'] = i

    teams_df = pd.DataFrame(team_data)[['Rank', 'Team_Name', 'Team_ELO', 'Skip_Name', 'Skip_ELO', 'Third_Name', 'Third_ELO', 'Second_Name', 'Second_ELO', 'Lead_Name', 'Lead_ELO']]
    teams_df.to_csv(output_dir / "womens_team_player_elos.csv", index=False)
    print(f"✓ Women's team and player ELOs saved: {output_dir / 'womens_team_player_elos.csv'}")

    print(f"\n📊 WOMEN'S ELO SIMULATION RESULTS\n{'=' * 40}\nTotal players: {len(player_data)}\nTotal teams: {len(team_data)}\n\n🏆 TOP 5 WOMEN'S PLAYERS:")
    for p in player_data[:5]: print(f"  {p['Rank']}. {p['Player_Name']} - {p['Final_ELO']} ELO ({p['Games']} games)")
    print(f"\n🥌 TOP 5 WOMEN'S TEAMS:")
    for t in team_data[:5]: print(f"  {t['Rank']}. {t['Team_Name']} - {t['Team_ELO']} ELO")

    return players_df, teams_df

if __name__ == "__main__":
    export_womens_player_and_team_elos()