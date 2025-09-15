import pandas as pd
import argparse
from collections import defaultdict

class CurlingLeagueELO:
    def __init__(self, initial_elo: int = 1500, k_factor: int = 32):
        self.initial_elo = initial_elo
        self.k_factor = k_factor
        self.player_elos = defaultdict(lambda: self.initial_elo)
        self.player_games = defaultdict(int)
        self.player_wins = defaultdict(int)
        self.game_history = []
    
    def expected_score(self, team_a_elo: float, team_b_elo: float) -> float:
        return 1 / (1 + 10**((team_b_elo - team_a_elo) / 400))
    
    def get_team_elo(self, players):
        valid_players = [p for p in players if p]
        if not valid_players: return self.initial_elo
        weights = [0.40, 0.30, 0.20, 0.10]
        weighted_elo = sum(self.player_elos[p] * (weights[i] if i < len(weights) else 0.01) for i, p in enumerate(valid_players))
        total_weight = sum(weights[i] if i < len(weights) else 0.01 for i in range(len(valid_players)))
        return weighted_elo / total_weight if total_weight > 0 else self.initial_elo
    
    def add_game_result(self, team_a_players: list, team_b_players: list, team_a_wins: bool = None, is_tie: bool = False):
        team_a = [p for p in team_a_players if p and str(p).strip() and str(p) != 'nan']
        team_b = [p for p in team_b_players if p and str(p).strip() and str(p) != 'nan']
        if not team_a or not team_b: return
        
        team_a_elo, team_b_elo = self.get_team_elo(team_a), self.get_team_elo(team_b)
        expected_a = self.expected_score(team_a_elo, team_b_elo)
        actual_a = 0.5 if (is_tie or team_a_wins is None) else (1 if team_a_wins else 0)
        actual_b = 1 - actual_a
        
        elo_change_a = self.k_factor * (actual_a - expected_a)
        elo_change_b = self.k_factor * (actual_b - (1 - expected_a))
        weights = [0.40, 0.30, 0.20, 0.10]
        
        for team, elo_change in [(team_a, elo_change_a), (team_b, elo_change_b)]:
            total_weight = sum(weights[i] if i < len(weights) else 0.01 for i in range(len(team)))
            for i, player in enumerate(team):
                weight = weights[i] if i < len(weights) else 0.01
                self.player_elos[player] += elo_change * (weight / total_weight)
                self.player_games[player] += 1
                if ((team == team_a and (team_a_wins or is_tie)) or (team == team_b and (not team_a_wins or is_tie))):
                    self.player_wins[player] += 0.5 if is_tie else 1
        
        self.game_history.append({'team_a': team_a, 'team_b': team_b, 'team_a_wins': team_a_wins, 'team_a_elo_before': team_a_elo, 'team_b_elo_before': team_b_elo, 'elo_change': elo_change_a})
    
    def get_player_elo(self, player_name: str) -> float:
        return self.player_elos.get(player_name, self.initial_elo)
    
    def get_player_stats(self, player_name: str) -> dict:
        games = self.player_games[player_name]
        wins = self.player_wins[player_name]
        return {'player': player_name, 'elo': self.player_elos[player_name], 'games': games, 'wins': wins, 'losses': games - wins, 'win_rate': (wins / games * 100) if games > 0 else 0}
    
    def get_top_players(self, min_games: int = 5, limit: int = 20) -> list:
        eligible = [self.get_player_stats(p) for p, g in self.player_games.items() if g >= min_games]
        return sorted(eligible, key=lambda x: x['elo'], reverse=True)[:limit]
    
    def add_player(self, player_name: str, starting_elo: int = None) -> str:
        elo = starting_elo or self.initial_elo
        self.player_elos[player_name] = elo
        return f"Added {player_name} with ELO {elo}"
    
    def get_league_stats(self) -> dict:
        elos = list(self.player_elos.values())
        return {'total_players': len(self.player_elos), 'active_players': len([p for p, g in self.player_games.items() if g > 0]), 'total_games': len(self.game_history), 'average_elo': sum(elos) / len(elos) if elos else self.initial_elo, 'highest_elo': max(elos) if elos else self.initial_elo, 'lowest_elo': min(elos) if elos else self.initial_elo}

def load_and_simulate_games():
    print("Loading curling data...")
    games_df = pd.read_excel('data/Curling Data.xlsx', sheet_name='MensGameLogs')
    teams_df = pd.read_excel('data/Curling Data.xlsx', sheet_name='MensTeams')
    
    rosters = {team.get('team_name'): [team.get('player_skip'), team.get('player_third'), team.get('player_second'), team.get('player_lead')] for _, team in teams_df.iterrows() if pd.notna(team.get('team_name'))}
    elo_system = CurlingLeagueELO()
    
    print(f"Simulating {len(games_df)} games...")
    games_processed = 0
    
    for _, game in games_df.iterrows():
        team_a_roster, team_b_roster = rosters.get(game.get('team_a_name')), rosters.get(game.get('team_b_name'))
        if team_a_roster and team_b_roster:
            score_a, score_b = game.get('team_a_score', 0), game.get('team_b_score', 0)
            elo_system.add_game_result(team_a_roster, team_b_roster, None if score_a == score_b else score_a > score_b, score_a == score_b)
            games_processed += 1
            if games_processed % 500 == 0: print(f"Processed {games_processed} games...")
    
    print(f"✓ Simulation complete! Processed {games_processed} games")
    return elo_system


def main():
    parser = argparse.ArgumentParser(description='Simple Curling League ELO System')
    parser.add_argument('--simulate', '-s', action='store_true', help='Simulate all games from data')
    parser.add_argument('--player', '-p', type=str, help='Get stats for specific player')
    parser.add_argument('--top', '-t', type=int, default=10, help='Show top N players')
    parser.add_argument('--min-games', '-m', type=int, default=10, help='Minimum games for rankings')
    parser.add_argument('--add-player', type=str, help='Add new player to league')
    parser.add_argument('--league-stats', '-l', action='store_true', help='Show league statistics')
    args = parser.parse_args()
    
    elo_system = load_and_simulate_games() if args.simulate else CurlingLeagueELO()
    if args.simulate:
        stats = elo_system.get_league_stats()
        print(f"\nLeague Statistics:\n  Total Players: {stats['total_players']}\n  Active Players: {stats['active_players']}\n  Games Processed: {stats['total_games']}\n  Average ELO: {stats['average_elo']:.1f}\n  ELO Range: {stats['lowest_elo']:.1f} - {stats['highest_elo']:.1f}")
    else:
        print("Created empty ELO system (use --simulate to load game data)")
    
    if args.add_player: print(elo_system.add_player(args.add_player))
    if args.player:
        stats = elo_system.get_player_stats(args.player)
        print(f"\n{stats['player']} Stats:\n  ELO Rating: {stats['elo']:.1f}\n  Games Played: {stats['games']}\n  Record: {stats['wins']}-{stats['losses']}\n  Win Rate: {stats['win_rate']:.1f}%")
    if args.league_stats:
        stats = elo_system.get_league_stats()
        print(f"\nLeague Statistics:")
        for key, value in stats.items():
            print(f"  {key.replace('_', ' ').title()}: {value:.1f}" if isinstance(value, float) else f"  {key.replace('_', ' ').title()}: {value}")
    
    if not args.player and (args.simulate or args.top):
        top_players = elo_system.get_top_players(args.min_games, args.top)
        if top_players:
            print(f"\nTop {len(top_players)} Players (min {args.min_games} games):\n{'Rank':<4} {'Player':<25} {'ELO':<8} {'Games':<6} {'W-L':<8} {'Win%':<6}\n{'-' * 65}")
            for i, p in enumerate(top_players, 1):
                print(f"{i:<4} {p['player']:<25} {p['elo']:<8.1f} {p['games']:<6} {p['wins']}-{p['losses']:<8} {p['win_rate']:<6.1f}%")
        else:
            print(f"No players found with minimum {args.min_games} games")

if __name__ == "__main__":
    main()