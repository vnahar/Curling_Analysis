import pandas as pd
import argparse
from collections import defaultdict


class CurlingLeagueELO:
    """ELO system for curling league with position-based weighting."""
    
    def __init__(self, initial_elo: int = 1500, k_factor: int = 32):
        """Initialize the ELO system."""
        self.initial_elo = initial_elo
        self.k_factor = k_factor
        
        # Player data storage
        self.player_elos = defaultdict(lambda: self.initial_elo)
        self.player_games = defaultdict(int)
        self.player_wins = defaultdict(int)
        self.game_history = []
    
    def expected_score(self, team_a_elo: float, team_b_elo: float) -> float:
        """Calculate expected win probability for team A."""
        return 1 / (1 + 10**((team_b_elo - team_a_elo) / 400))
    
    def get_team_elo(self, players):
        """Calculate team ELO as weighted average based on position importance."""
        if not players:
            return self.initial_elo
        
        valid_players = [p for p in players if p]  # Remove None/empty players
        if not valid_players:
            return self.initial_elo
        
        # Position weights: Skip > Fourth > Third > Second > Lead
        # Players list order: [skip, fourth, third, second, lead]
        weights = [0.40, 0.25, 0.20, 0.10, 0.05]  # Skip has most influence
        
        total_weight = 0
        weighted_elo = 0
        
        for i, player in enumerate(valid_players):
            if i < len(weights):  # Use positional weight
                weight = weights[i]
            else:  # Extra players get minimal weight
                weight = 0.01
            
            weighted_elo += self.player_elos[player] * weight
            total_weight += weight
        
        return weighted_elo / total_weight if total_weight > 0 else self.initial_elo
    
    def add_game_result(self, team_a_players: list, team_b_players: list, team_a_wins: bool = None, is_tie: bool = False):
        """
        Process a game result and update all player ELOs.
        
        Args:
            team_a_players: List of player names for team A
            team_b_players: List of player names for team B  
            team_a_wins: True if team A won, False if team B won, None if tie
            is_tie: True if the game was a tie
        """
        # Clean player lists (remove None/empty values)
        team_a = [p for p in team_a_players if p and str(p).strip() and str(p) != 'nan']
        team_b = [p for p in team_b_players if p and str(p).strip() and str(p) != 'nan']
        
        if not team_a or not team_b:
            return  # Skip if either team has no valid players
        
        # Calculate current team ELOs
        team_a_elo = self.get_team_elo(team_a)
        team_b_elo = self.get_team_elo(team_b)
        
        # Calculate expected scores
        expected_a = self.expected_score(team_a_elo, team_b_elo)
        expected_b = 1 - expected_a
        
        # Actual scores (1 for win, 0 for loss, 0.5 for tie)
        if is_tie or team_a_wins is None:
            actual_a = actual_b = 0.5
        else:
            actual_a = 1 if team_a_wins else 0
            actual_b = 0 if team_a_wins else 1
        
        # Calculate ELO changes
        elo_change_a = self.k_factor * (actual_a - expected_a)
        elo_change_b = self.k_factor * (actual_b - expected_b)
        
        # Update players with correct proportional distribution
        weights = [0.40, 0.25, 0.20, 0.10, 0.05]  # Skip, Fourth, Third, Second, Lead
        
        # Calculate total weight for team A
        team_a_total_weight = sum(weights[i] if i < len(weights) else 0.01 for i in range(len(team_a)))
        
        for i, player in enumerate(team_a):
            individual_weight = weights[i] if i < len(weights) else 0.01
            player_change = elo_change_a * (individual_weight / team_a_total_weight)
            
            self.player_elos[player] += player_change
            self.player_games[player] += 1
            if team_a_wins or (is_tie and actual_a == 0.5):
                if is_tie:
                    self.player_wins[player] += 0.5  # Half win for tie
                else:
                    self.player_wins[player] += 1
        
        # Calculate total weight for team B
        team_b_total_weight = sum(weights[i] if i < len(weights) else 0.01 for i in range(len(team_b)))
        
        for i, player in enumerate(team_b):
            individual_weight = weights[i] if i < len(weights) else 0.01
            player_change = elo_change_b * (individual_weight / team_b_total_weight)
            
            self.player_elos[player] += player_change
            self.player_games[player] += 1
            if not team_a_wins or (is_tie and actual_b == 0.5):
                if is_tie:
                    self.player_wins[player] += 0.5  # Half win for tie
                elif not team_a_wins:
                    self.player_wins[player] += 1
        
        # Store game history
        self.game_history.append({
            'team_a': team_a,
            'team_b': team_b,
            'team_a_wins': team_a_wins,
            'team_a_elo_before': team_a_elo,
            'team_b_elo_before': team_b_elo,
            'elo_change': elo_change_a
        })
    
    def get_player_elo(self, player_name: str) -> float:
        """Get current ELO rating for a player."""
        return self.player_elos.get(player_name, self.initial_elo)
    
    def get_player_stats(self, player_name: str) -> dict:
        games = self.player_games[player_name]
        wins = self.player_wins[player_name]
        losses = games - wins
        win_rate = (wins / games * 100) if games > 0 else 0
        
        return {
            'player': player_name,
            'elo': self.player_elos[player_name],
            'games': games,
            'wins': wins,
            'losses': losses,
            'win_rate': win_rate
        }
    
    def get_top_players(self, min_games: int = 5, limit: int = 20) -> list:
        eligible_players = []
        
        for player, games in self.player_games.items():
            if games >= min_games:
                stats = self.get_player_stats(player)
                eligible_players.append(stats)
        
        # Sort by ELO rating
        eligible_players.sort(key=lambda x: x['elo'], reverse=True)
        return eligible_players[:limit]
    
    def add_player(self, player_name: str, starting_elo: int = None) -> str:
        if starting_elo is None:
            starting_elo = self.initial_elo
        self.player_elos[player_name] = starting_elo
        return f"Added {player_name} with ELO {starting_elo}"
    
    def get_league_stats(self) -> dict:
        total_players = len(self.player_elos)
        total_games = len(self.game_history)
        active_players = len([p for p, games in self.player_games.items() if games > 0])
        
        if self.player_elos:
            avg_elo = sum(self.player_elos.values()) / len(self.player_elos)
            highest_elo = max(self.player_elos.values())
            lowest_elo = min(self.player_elos.values())
        else:
            avg_elo = highest_elo = lowest_elo = self.initial_elo
        
        return {
            'total_players': total_players,
            'active_players': active_players,
            'total_games': total_games,
            'average_elo': avg_elo,
            'highest_elo': highest_elo,
            'lowest_elo': lowest_elo
        }


def load_and_simulate_games():
    """Load real curling data and simulate all games."""
    print("Loading curling data...")
    
    # Load data
    games_df = pd.read_excel('Curling Data.xlsx', sheet_name='MensGameLogs')
    teams_df = pd.read_excel('Curling Data.xlsx', sheet_name='MensTeams')
    
    # Create team roster lookup
    rosters = {}
    for _, team in teams_df.iterrows():
        team_name = team.get('team_name')
        if pd.notna(team_name):
            rosters[team_name] = [
                team.get('player_skip'),
                team.get('player_fourth'), 
                team.get('player_third'),
                team.get('player_second'),
                team.get('player_lead')
            ]
    
    # Initialize ELO system
    elo_system = CurlingLeagueELO()
    
    print(f"Simulating {len(games_df)} games...")
    games_processed = 0
    
    for _, game in games_df.iterrows():
        team_a_name = game.get('team_a_name')
        team_b_name = game.get('team_b_name')
        
        # Get rosters
        team_a_roster = rosters.get(team_a_name)
        team_b_roster = rosters.get(team_b_name)
        
        if team_a_roster and team_b_roster:
            # Determine winner
            score_a = game.get('team_a_score', 0)
            score_b = game.get('team_b_score', 0)
            
            # Process all games including ties
            if score_a == score_b:
                # Handle tie
                elo_system.add_game_result(
                    team_a_players=team_a_roster,
                    team_b_players=team_b_roster,
                    team_a_wins=None,
                    is_tie=True
                )
            else:
                # Handle win/loss
                team_a_wins = score_a > score_b
                elo_system.add_game_result(
                    team_a_players=team_a_roster,
                    team_b_players=team_b_roster,
                    team_a_wins=team_a_wins
                )
            games_processed += 1
        
        if games_processed % 500 == 0 and games_processed > 0:
            print(f"Processed {games_processed} games...")
    
    print(f"✓ Simulation complete! Processed {games_processed} games")
    return elo_system


def main():
    """Main function with command line interface."""
    parser = argparse.ArgumentParser(description='Simple Curling League ELO System')
    parser.add_argument('--simulate', '-s', action='store_true', 
                       help='Simulate all games from data')
    parser.add_argument('--player', '-p', type=str, 
                       help='Get stats for specific player')
    parser.add_argument('--top', '-t', type=int, default=10, 
                       help='Show top N players')
    parser.add_argument('--min-games', '-m', type=int, default=10, 
                       help='Minimum games for rankings')
    parser.add_argument('--add-player', type=str, 
                       help='Add new player to league')
    parser.add_argument('--league-stats', '-l', action='store_true',
                       help='Show league statistics')
    
    args = parser.parse_args()
    
    if args.simulate:
        # Load and simulate all games
        elo_system = load_and_simulate_games()
        
        # Show league stats
        stats = elo_system.get_league_stats()
        print(f"\nLeague Statistics:")
        print(f"  Total Players: {stats['total_players']}")
        print(f"  Active Players: {stats['active_players']}")
        print(f"  Games Processed: {stats['total_games']}")
        print(f"  Average ELO: {stats['average_elo']:.1f}")
        print(f"  ELO Range: {stats['lowest_elo']:.1f} - {stats['highest_elo']:.1f}")
        
    else:
        # Create empty system for manual testing
        elo_system = CurlingLeagueELO()
        print("Created empty ELO system (use --simulate to load game data)")
    
    if args.add_player:
        result = elo_system.add_player(args.add_player)
        print(result)
    
    if args.player:
        stats = elo_system.get_player_stats(args.player)
        print(f"\n{stats['player']} Stats:")
        print(f"  ELO Rating: {stats['elo']:.1f}")
        print(f"  Games Played: {stats['games']}")
        print(f"  Record: {stats['wins']}-{stats['losses']}")
        print(f"  Win Rate: {stats['win_rate']:.1f}%")
    
    if args.league_stats:
        stats = elo_system.get_league_stats()
        print(f"\nLeague Statistics:")
        for key, value in stats.items():
            if isinstance(value, float):
                print(f"  {key.replace('_', ' ').title()}: {value:.1f}")
            else:
                print(f"  {key.replace('_', ' ').title()}: {value}")
    
    # Show top players if not doing specific player lookup
    if not args.player and (args.simulate or args.top):
        top_players = elo_system.get_top_players(args.min_games, args.top)
        
        if top_players:
            print(f"\nTop {len(top_players)} Players (min {args.min_games} games):")
            print(f"{'Rank':<4} {'Player':<25} {'ELO':<8} {'Games':<6} {'W-L':<8} {'Win%':<6}")
            print("-" * 65)
            
            for i, player in enumerate(top_players, 1):
                record = f"{player['wins']}-{player['losses']}"
                print(f"{i:<4} {player['player']:<25} {player['elo']:<8.1f} "
                      f"{player['games']:<6} {record:<8} {player['win_rate']:<6.1f}%")
        else:
            print(f"No players found with minimum {args.min_games} games")


if __name__ == "__main__":
    main()