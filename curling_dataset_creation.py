"""
Unified Curling Dataset Generator
================================

Enterprise-level data integration system that combines ELO ratings with game scenarios
to create a comprehensive dataset for machine learning and advanced analytics.

Required Schema:
- End_Number: Which end of the game (1-10)
- Score_Difference: Point differential (positive = team ahead, negative = team behind)
- Has_Hammer: Whether the team has hammer advantage (True/False)
- Team_ELO: Current ELO rating of the team
- Opponent_ELO: Current ELO rating of the opponent
- Won_Game: Whether the team ultimately won the game (True/False)
"""

import pandas as pd
import numpy as np
import logging
import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from enum import Enum
from sklearn.model_selection import train_test_split as sklearn_train_test_split

from simple_curling_elo import CurlingLeagueELO


class DataQuality(Enum):
    """Data quality levels for validation."""
    CRITICAL = "critical"
    WARNING = "warning"
    INFO = "info"


@dataclass
class ValidationResult:
    """Container for data validation results."""
    quality_level: DataQuality
    message: str
    count: int = 0
    details: Optional[Dict[str, Any]] = None


@dataclass
class UnifiedRecord:
    """Container for a unified dataset record."""
    game_id: str
    end_number: int
    score_difference: int
    has_hammer: bool
    team_elo: float
    opponent_elo: float
    won_game: bool
    team_name: str
    opponent_name: str
    
    def to_dict(self, ml_ready: bool = False) -> Dict[str, Any]:
        """Convert to dictionary for DataFrame creation."""
        data = {
            'Game_ID': self.game_id,
            'End_Number': self.end_number,
            'Score_Difference': self.score_difference,
            'Has_Hammer': self.has_hammer,
            'Team_ELO': self.team_elo,
            'Opponent_ELO': self.opponent_elo,
            'Won_Game': self.won_game,
            'Team_Name': self.team_name,
            'Opponent_Name': self.opponent_name
        }
        
        if ml_ready:
            # Convert booleans to numeric for ML
            data['Has_Hammer'] = 1 if self.has_hammer else 0
            data['Won_Game'] = 1 if self.won_game else 0
            # Add ELO difference feature
            data['ELO_Difference'] = self.team_elo - self.opponent_elo
        
        return data


class CurlingDataValidator:
    """Validates data quality and consistency."""
    
    def __init__(self, logger: logging.Logger):
        self.logger = logger
        self.validation_results: List[ValidationResult] = []
    
    def validate_elo_ratings(self, elo_system: CurlingLeagueELO) -> List[ValidationResult]:
        """Validate ELO rating system integrity."""
        results = []
        
        # Check for reasonable ELO distribution
        all_elos = list(elo_system.player_elos.values())
        if all_elos:
            min_elo = min(all_elos)
            max_elo = max(all_elos)
            std_elo = np.std(all_elos)
            
            if max_elo - min_elo > 1000:
                results.append(ValidationResult(
                    DataQuality.WARNING,
                    f"ELO range very wide: {min_elo:.0f} - {max_elo:.0f}",
                    details={'min': min_elo, 'max': max_elo, 'std': std_elo}
                ))
            
            if std_elo < 50:
                results.append(ValidationResult(
                    DataQuality.WARNING,
                    f"ELO ratings too compressed: std={std_elo:.1f}",
                    details={'std': std_elo}
                ))
        
        # Check for players with insufficient games
        new_players = sum(1 for games in elo_system.player_games.values() if games < 5)
        total_players = len(elo_system.player_games)
        
        if new_players / total_players > 0.5:
            results.append(ValidationResult(
                DataQuality.WARNING,
                f"High proportion of new players: {new_players}/{total_players}",
                count=new_players
            ))
        
        results.append(ValidationResult(
            DataQuality.INFO,
            f"ELO system validated: {total_players} players, {len(elo_system.game_history)} games",
            count=total_players
        ))
        
        return results
    
    def validate_unified_dataset(self, records: List[UnifiedRecord]) -> List[ValidationResult]:
        """Validate the unified dataset."""
        results = []
        
        if not records:
            results.append(ValidationResult(
                DataQuality.CRITICAL,
                "No records generated in unified dataset"
            ))
            return results
        
        # Check for reasonable data distribution
        end_numbers = [r.end_number for r in records]
        score_diffs = [r.score_difference for r in records]
        
        # Validate end number distribution
        end_counts = pd.Series(end_numbers).value_counts().sort_index()
        if len(end_counts) < 5:
            results.append(ValidationResult(
                DataQuality.WARNING,
                f"Limited end number coverage: {list(end_counts.index)}",
                details={'end_distribution': end_counts.to_dict()}
            ))
        
        # Validate score difference range
        min_diff = min(score_diffs)
        max_diff = max(score_diffs)
        
        if abs(min_diff) > 15 or max_diff > 15:
            results.append(ValidationResult(
                DataQuality.WARNING,
                f"Extreme score differences: {min_diff} to {max_diff}",
                details={'min': min_diff, 'max': max_diff}
            ))
        
        # Check for data balance
        win_rate = sum(r.won_game for r in records) / len(records)
        if win_rate < 0.3 or win_rate > 0.7:
            results.append(ValidationResult(
                DataQuality.WARNING,
                f"Imbalanced win rate: {win_rate:.1%}",
                details={'win_rate': win_rate}
            ))
        
        results.append(ValidationResult(
            DataQuality.INFO,
            f"Dataset validated: {len(records)} records generated",
            count=len(records)
        ))
        
        return results


class UnifiedDatasetGenerator:
    """Enterprise-level unified dataset generator."""
    
    def __init__(self, 
                 game_data_path: str = 'Curling Data.xlsx',
                 output_dir: str = 'output',
                 log_level: str = 'INFO'):
        """
        Initialize the dataset generator.
        
        Args:
            game_data_path: Path to the Excel file with game data
            output_dir: Directory for output files
            log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        """
        self.game_data_path = game_data_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Initialize logging
        self.logger = self._setup_logging(log_level)
        
        # Initialize validator
        self.validator = CurlingDataValidator(self.logger)
        
        # Data storage
        self.elo_system: Optional[CurlingLeagueELO] = None
        self.game_data: Optional[pd.DataFrame] = None
        self.team_rosters: Optional[Dict[str, List[str]]] = None
        self.unified_records: List[UnifiedRecord] = []
    
    def _setup_logging(self, log_level: str) -> logging.Logger:
        """Setup enterprise logging configuration."""
        logger = logging.getLogger('UnifiedDataset')
        logger.setLevel(getattr(logging, log_level.upper()))
        
        # File handler
        log_file = self.output_dir / f'dataset_generation_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(getattr(logging, log_level.upper()))
        
        # Formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        
        return logger
    
    def load_data_sources(self) -> None:
        """Load and validate all data sources."""
        self.logger.info("Loading data sources...")
        
        try:
            # Load game data
            self.game_data = pd.read_excel(self.game_data_path, sheet_name='MensGameLogs')
            self.logger.info(f"Loaded {len(self.game_data)} games from {self.game_data_path}")
            
            # Load team rosters
            teams_df = pd.read_excel(self.game_data_path, sheet_name='MensTeams')
            self.team_rosters = {}
            
            for _, team in teams_df.iterrows():
                team_name = team.get('team_name')
                if pd.notna(team_name):
                    self.team_rosters[team_name] = [
                        team.get('player_skip'),
                        team.get('player_fourth'),
                        team.get('player_third'),
                        team.get('player_second'),
                        team.get('player_lead')
                    ]
            
            self.logger.info(f"Loaded {len(self.team_rosters)} team rosters")
            
        except Exception as e:
            self.logger.error(f"Failed to load data sources: {str(e)}")
            raise
    
    def generate_elo_ratings(self) -> None:
        """Generate ELO ratings for all players and teams."""
        self.logger.info("Generating ELO ratings...")
        
        if self.game_data is None or self.team_rosters is None:
            raise ValueError("Data sources must be loaded first")
        
        self.elo_system = CurlingLeagueELO()
        games_processed = 0
        
        for _, game in self.game_data.iterrows():
            team_a_name = game.get('team_a_name')
            team_b_name = game.get('team_b_name')
            
            team_a_roster = self.team_rosters.get(team_a_name)
            team_b_roster = self.team_rosters.get(team_b_name)
            
            if team_a_roster and team_b_roster:
                score_a = game.get('team_a_score', 0)
                score_b = game.get('team_b_score', 0)
                
                if score_a == score_b:
                    # Handle tie
                    self.elo_system.add_game_result(
                        team_a_roster, team_b_roster, 
                        team_a_wins=None, is_tie=True
                    )
                else:
                    # Handle win/loss
                    team_a_wins = score_a > score_b
                    self.elo_system.add_game_result(
                        team_a_roster, team_b_roster, team_a_wins
                    )
                
                games_processed += 1
                
                if games_processed % 500 == 0:
                    self.logger.debug(f"Processed {games_processed} games for ELO calculation")
        
        self.logger.info(f"ELO generation complete: {games_processed} games processed")
        
        # Validate ELO system
        validation_results = self.validator.validate_elo_ratings(self.elo_system)
        for result in validation_results:
            if result.quality_level == DataQuality.CRITICAL:
                self.logger.error(result.message)
            elif result.quality_level == DataQuality.WARNING:
                self.logger.warning(result.message)
            else:
                self.logger.info(result.message)
    
    def safe_numeric_conversion(self, value: Any) -> int:
        """Safely convert value to integer."""
        try:
            result = pd.to_numeric(value, errors='coerce')
            return 0 if pd.isna(result) else int(result)
        except (ValueError, TypeError):
            return 0
    
    def determine_hammer_status(self, game: pd.Series) -> Tuple[str, bool]:
        """Determine initial hammer status for the game."""
        if pd.isna(game.get('hammer_team')):
            return None, False
        
        hammer_id = (game['team_a_id'] if game['hammer_team'] == game['team_a_name'] 
                     else game['team_b_id'])
        team_a_has_hammer = (hammer_id == game['team_a_id'])
        
        return hammer_id, team_a_has_hammer
    
    def update_hammer_for_end(self, team_a_has_hammer: bool, end_num: int, game: pd.Series) -> bool:
        """Update hammer status based on previous end scoring."""
        if end_num <= 1:
            return team_a_has_hammer
        
        prev_end_a = self.safe_numeric_conversion(game.get(f'end{end_num-1}_team_a_score'))
        prev_end_b = self.safe_numeric_conversion(game.get(f'end{end_num-1}_team_b_score'))
        
        if prev_end_a > 0:
            return False  # Team A scored, loses hammer
        elif prev_end_b > 0:
            return True   # Team B scored, Team A gets hammer
        else:
            return team_a_has_hammer  # Blank end, hammer unchanged
    
    def generate_unified_records(self) -> None:
        """Generate unified dataset records."""
        self.logger.info("Generating unified dataset records...")
        
        if self.game_data is None or self.elo_system is None or self.team_rosters is None:
            raise ValueError("All data sources must be loaded and ELO system generated first")
        
        self.unified_records = []
        records_generated = 0
        games_skipped = 0
        
        for _, game in self.game_data.iterrows():
            try:
                game_records = self._process_single_game(game)
                self.unified_records.extend(game_records)
                records_generated += len(game_records)
                
                if records_generated % 1000 == 0:
                    self.logger.debug(f"Generated {records_generated} records so far...")
                    
            except Exception as e:
                games_skipped += 1
                self.logger.debug(f"Skipped game {game.get('game_id', 'unknown')}: {str(e)}")
        
        self.logger.info(f"Record generation complete: {records_generated} records from {len(self.game_data) - games_skipped} games")
        if games_skipped > 0:
            self.logger.warning(f"Skipped {games_skipped} games due to missing data")
        
        # Validate unified dataset
        validation_results = self.validator.validate_unified_dataset(self.unified_records)
        for result in validation_results:
            if result.quality_level == DataQuality.CRITICAL:
                self.logger.error(result.message)
            elif result.quality_level == DataQuality.WARNING:
                self.logger.warning(result.message)
            else:
                self.logger.info(result.message)
    
    def _process_single_game(self, game: pd.Series) -> List[UnifiedRecord]:
        """Process a single game and generate all scenario records."""
        records = []
        
        # Validate required data
        if pd.isna(game.get('winner_id')) or pd.isna(game.get('hammer_team')):
            return records
        
        team_a_name = game.get('team_a_name')
        team_b_name = game.get('team_b_name')
        
        if not team_a_name or not team_b_name:
            return records
        
        team_a_roster = self.team_rosters.get(team_a_name)
        team_b_roster = self.team_rosters.get(team_b_name)
        
        if not team_a_roster or not team_b_roster:
            return records
        
        # Get team ELO ratings
        team_a_elo = self.elo_system.get_team_elo(team_a_roster)
        team_b_elo = self.elo_system.get_team_elo(team_b_roster)
        
        # Determine game winner
        winner_is_team_a = game['winner_id'] == game['team_a_id']
        
        # Initialize hammer tracking
        hammer_id, team_a_has_hammer = self.determine_hammer_status(game)
        if hammer_id is None:
            return records
        
        score_a = score_b = 0
        
        # Process each end
        for end_num in range(1, 11):
            end_a_col = f'end{end_num}_team_a_score'
            end_b_col = f'end{end_num}_team_b_score'
            
            # Check if end data exists
            if end_a_col not in game.index or pd.isna(game[end_a_col]):
                break
            
            end_a_score = self.safe_numeric_conversion(game[end_a_col])
            end_b_score = self.safe_numeric_conversion(game[end_b_col])
            
            # Skip invalid ends
            if end_a_score > 0 and end_b_score > 0:
                break
            
            # Update hammer status for this end
            team_a_has_hammer = self.update_hammer_for_end(team_a_has_hammer, end_num, game)
            
            # Update cumulative scores
            score_a += end_a_score
            score_b += end_b_score
            score_difference = score_a - score_b
            
            # Create records for both teams
            # Team A record
            records.append(UnifiedRecord(
                game_id=str(game.get('game_id', 'unknown')),
                end_number=end_num,
                score_difference=score_difference,
                has_hammer=team_a_has_hammer,
                team_elo=team_a_elo,
                opponent_elo=team_b_elo,
                won_game=winner_is_team_a,
                team_name=team_a_name,
                opponent_name=team_b_name
            ))
            
            # Team B record
            records.append(UnifiedRecord(
                game_id=str(game.get('game_id', 'unknown')),
                end_number=end_num,
                score_difference=-score_difference,  # Flip perspective
                has_hammer=not team_a_has_hammer,
                team_elo=team_b_elo,
                opponent_elo=team_a_elo,
                won_game=not winner_is_team_a,
                team_name=team_b_name,
                opponent_name=team_a_name
            ))
        
        return records
    
    def export_dataset(self, 
                      filename: str = None,
                      formats: List[str] = ['csv'],
                      ml_ready: bool = False,
                      train_test_split: bool = False,
                      test_size: float = 0.2,
                      random_state: int = 42) -> Dict[str, str]:
        """
        Export the unified dataset in multiple formats.
        
        Args:
            filename: Base filename (without extension)
            formats: List of formats to export ('csv', 'parquet', 'json')
            ml_ready: Convert booleans to numeric and add ELO_Difference
            train_test_split: Split data into train/test sets
            test_size: Proportion of data for testing (0.2 = 20%)
            random_state: Random seed for reproducible splits
            
        Returns:
            Dictionary mapping format to output file path
        """
        if not self.unified_records:
            raise ValueError("No unified records to export. Generate dataset first.")
        
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"unified_curling_dataset_{timestamp}"
        
        # Convert records to DataFrame
        data_dicts = [record.to_dict(ml_ready=ml_ready) for record in self.unified_records]
        df = pd.DataFrame(data_dicts)
        
        # Reorder columns to match required schema
        if ml_ready:
            column_order = [
                'End_Number', 'Score_Difference', 'Has_Hammer', 
                'Team_ELO', 'Opponent_ELO', 'ELO_Difference', 'Won_Game',
                'Game_ID', 'Team_Name', 'Opponent_Name'
            ]
        else:
            column_order = [
                'End_Number', 'Score_Difference', 'Has_Hammer', 
                'Team_ELO', 'Opponent_ELO', 'Won_Game',
                'Game_ID', 'Team_Name', 'Opponent_Name'
            ]
        df = df[column_order]
        
        # Handle train/test split
        datasets = {'full': df}
        if train_test_split:
            # Use sklearn's proper random split
            train_df, test_df = sklearn_train_test_split(
                df, 
                test_size=test_size, 
                random_state=random_state,
                stratify=df['Won_Game']  # Stratify to maintain win/loss balance
            )
            
            datasets = {
                'train': train_df,
                'test': test_df,
                'full': df
            }
            self.logger.info(f"Split dataset: {len(datasets['train'])} train, {len(datasets['test'])} test")
            self.logger.info(f"Train win rate: {train_df['Won_Game'].mean():.3f}, Test win rate: {test_df['Won_Game'].mean():.3f}")
        
        output_files = {}
        
        for dataset_name, data in datasets.items():
            for format_type in formats:
                file_suffix = f"_{dataset_name}" if dataset_name != 'full' else ""
                
                if format_type == 'csv':
                    output_path = self.output_dir / f"{filename}{file_suffix}.csv"
                    data.to_csv(output_path, index=False)
                    
                elif format_type == 'parquet':
                    try:
                        output_path = self.output_dir / f"{filename}{file_suffix}.parquet"
                        data.to_parquet(output_path, index=False)
                    except ImportError as e:
                        self.logger.warning(f"Parquet export failed: {e}")
                        continue
                    
                elif format_type == 'json':
                    output_path = self.output_dir / f"{filename}{file_suffix}.json"
                    data.to_json(output_path, orient='records', indent=2)
                    
                else:
                    self.logger.warning(f"Unsupported format: {format_type}")
                    continue
                
                key = f"{format_type}_{dataset_name}" if dataset_name != 'full' else format_type
                output_files[key] = str(output_path)
                self.logger.info(f"Exported {len(data)} records to {output_path}")
        
        # Export data summary (use full dataset)
        summary_df = datasets['full'] if train_test_split else df
        self._export_data_summary(summary_df, filename)
        
        return output_files
    
    def _export_data_summary(self, df: pd.DataFrame, base_filename: str) -> None:
        """Export data summary and statistics."""
        summary_path = self.output_dir / f"{base_filename}_summary.txt"
        
        with open(summary_path, 'w') as f:
            f.write("UNIFIED CURLING DATASET SUMMARY\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"Total Records: {len(df):,}\n")
            f.write(f"Unique Games: {df['Game_ID'].nunique():,}\n")
            f.write(f"Unique Teams: {df['Team_Name'].nunique():,}\n\n")
            
            f.write("End Number Distribution:\n")
            end_dist = df['End_Number'].value_counts().sort_index()
            for end, count in end_dist.items():
                f.write(f"  End {end}: {count:,} records\n")
            
            f.write(f"\nScore Difference Range: {df['Score_Difference'].min()} to {df['Score_Difference'].max()}\n")
            f.write(f"Hammer Distribution: {df['Has_Hammer'].value_counts().to_dict()}\n")
            f.write(f"Win Rate: {df['Won_Game'].mean():.1%}\n")
            
            f.write(f"\nELO Statistics:\n")
            f.write(f"  Team ELO Range: {df['Team_ELO'].min():.0f} - {df['Team_ELO'].max():.0f}\n")
            f.write(f"  Mean Team ELO: {df['Team_ELO'].mean():.0f}\n")
            f.write(f"  ELO Std Dev: {df['Team_ELO'].std():.0f}\n")
        
        self.logger.info(f"Data summary exported to {summary_path}")
    
    def generate_complete_dataset(self) -> None:
        """
        Complete pipeline to generate unified dataset records.
        """
        self.logger.info("Starting complete dataset generation pipeline...")
        
        try:
            # Execute full pipeline
            self.load_data_sources()
            self.generate_elo_ratings()
            self.generate_unified_records()
            
            self.logger.info("Dataset generation pipeline completed successfully!")
            
        except Exception as e:
            self.logger.error(f"Pipeline failed: {str(e)}")
            raise


def main():
    """Main execution function with command line interface."""
    parser = argparse.ArgumentParser(description='Generate unified curling dataset')
    parser.add_argument('--input', '-i', default='Curling Data.xlsx',
                       help='Input Excel file path')
    parser.add_argument('--output-dir', '-o', default='output',
                       help='Output directory')
    parser.add_argument('--filename', '-f', 
                       help='Output filename (without extension)')
    parser.add_argument('--formats', nargs='+', default=['csv', 'parquet'],
                       choices=['csv', 'parquet', 'json'],
                       help='Export formats')
    parser.add_argument('--log-level', default='INFO',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='Logging level')
    parser.add_argument('--ml-ready', action='store_true',
                       help='Convert to ML-ready format (numeric booleans, ELO_Difference)')
    parser.add_argument('--train-test-split', action='store_true',
                       help='Split dataset into train/test sets')
    parser.add_argument('--test-size', type=float, default=0.2,
                       help='Test set proportion (default: 0.2)')
    parser.add_argument('--random-state', type=int, default=42,
                       help='Random seed for reproducible splits')
    
    args = parser.parse_args()
    
    # Initialize generator
    generator = UnifiedDatasetGenerator(
        game_data_path=args.input,
        output_dir=args.output_dir,
        log_level=args.log_level
    )
    
    # Generate dataset
    try:
        generator.generate_complete_dataset()
        
        # Export with specified options
        output_files = generator.export_dataset(
            filename=args.filename,
            formats=args.formats,
            ml_ready=args.ml_ready,
            train_test_split=args.train_test_split,
            test_size=args.test_size,
            random_state=args.random_state
        )
        
        print("\n" + "="*60)
        print("DATASET GENERATION COMPLETE")
        print("="*60)
        print(f"Records generated: {len(generator.unified_records):,}")
        
        print("\nOutput files:")
        for format_type, file_path in output_files.items():
            print(f"  {format_type.upper()}: {file_path}")
        
    except Exception as e:
        print(f"Error: {str(e)}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())