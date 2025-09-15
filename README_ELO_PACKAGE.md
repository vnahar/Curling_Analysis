# Curling ELO Rating System - Deployment Package

## Overview
This package generates individual player ELO ratings and team ELO ratings from curling game data using a position-weighted system.

## Required Files

### 1. Core System Files
- **`elo_calculator.py`** - Main ELO calculation engine
- **`export_player_elos.py`** - Script to generate ELO ratings and export CSVs
- **`data/Curling Data.xlsx`** - Excel file with game data (sheets: MensGameLogs, MensTeams)

### 2. Generated Output Files
- **`output/individual_player_elos.csv`** - Individual player rankings
- **`output/team_player_elos.csv`** - Team ELO ratings with individual players

## Usage Instructions

### Step 1: Setup
1. Ensure you have Python with pandas installed
2. Place all files in the same directory
3. Make sure `data/Curling Data.xlsx` exists with the required sheets

### Step 2: Generate ELO Ratings
```bash
python export_player_elos.py
```

This will:
- Load 2,559 games from the Excel file
- Simulate all games to calculate ELO ratings
- Generate individual player ELOs (648 players)
- Calculate team ELOs using position weighting
- Export results to CSV files in `output/` directory

## ELO System Details

### Position Weighting (4 players)
- **Skip**: 40% - Team captain, most influential
- **Third**: 30% - Vice-skip, second most important  
- **Second**: 20% - Support player
- **Lead**: 10% - Sets up ends

### ELO Parameters
- **Starting ELO**: 1500 for all players
- **K-Factor**: 32 (determines rating change magnitude)
- **Team ELO**: Weighted average of player ELOs

## Output Files Structure

### individual_player_elos.csv
```
Rank,Player_Name,Final_ELO,Games_Played,Wins,Losses,Win_Rate
1,Bruce Mouat,1787.8,167,120,47,71.9
2,Matt Dunstone,1747.3,170,113,57,66.5
...
```

### team_player_elos.csv  
```
Rank,Team_Name,Team_ELO,Skip_Name,Skip_ELO,Third_Name,Third_ELO,Second_Name,Second_ELO,Lead_Name,Lead_ELO
1,Mouat,1715.8,Bruce Mouat,1787.8,Grant Hardie,1715.8,Bobby Lammie,1643.9,Hammy McMillan Jr.,1571.9
2,Dunstone,1679.4,Matt Dunstone,1747.3,Braeden Moskowy,1685.5,Catlin Schneider,1593.0,Dustin Kidby,1561.8
...
```

## Sample Results (Current Dataset)

### Top 5 Players:
1. Bruce Mouat - 1787.8 ELO (71.9% win rate)
2. Matt Dunstone - 1747.3 ELO (66.5% win rate)
3. Ross Whyte - 1731.3 ELO (64.4% win rate)
4. Yannick Schwaller - 1724.8 ELO (61.3% win rate)
5. Grant Hardie - 1715.8 ELO (71.9% win rate)

### Top 5 Teams:
1. Mouat - 1715.8 ELO
2. Dunstone - 1679.4 ELO
3. Whyte - 1673.5 ELO
4. Gushue - 1651.7 ELO
5. Jacobs - 1647.0 ELO

## Technical Notes

- System processes ~2,346 games successfully
- Handles ties with 0.5 win credit to both teams
- Uses stratified random sampling for balanced results
- Individual player ELOs combine via weighted average to create team strength
- ELO changes are proportionally distributed based on position importance

## Requirements

- Python 3.7+
- pandas library
- openpyxl (for Excel file reading)

## Troubleshooting

1. **FileNotFoundError**: Ensure `data/Curling Data.xlsx` exists
2. **Missing sheets**: Verify Excel file has 'MensGameLogs' and 'MensTeams' sheets
3. **Permission errors**: Ensure write access to `output/` directory
4. **Import errors**: Install required packages with `pip install pandas openpyxl`