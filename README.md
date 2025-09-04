# 🥌 Curling Analysis - Comeback Scenarios

Comprehensive analysis of curling comeback scenarios when teams are trailing with/without hammer advantage.

## 📊 Key Findings

**Surprising Result**: Teams trailing WITHOUT hammer actually have slightly better comeback rates than teams WITH hammer!

### Comeback Win Rates by Deficit:

| Points Behind | WITH Hammer | WITHOUT Hammer | Hammer Effect |
|---------------|-------------|----------------|---------------|
| **Down 1**    | 9.8% (6,792 games) | **10.1%** (7,299 games) | -0.3% disadvantage |
| **Down 2**    | 4.6% (4,684 games) | **4.9%** (5,480 games) | -0.3% disadvantage |
| **Down 3**    | 2.5% (3,080 games) | 2.4% (3,121 games) | +0.1% advantage |
| **Down 4+**   | <1% both scenarios | <1% both scenarios | Negligible |

## 📁 Generated Files

### Analysis Scripts:
- `complete_deficit_analysis.py` - Complete analysis (hammer + no-hammer)
- `hammer_deficit_analysis.py` - Focused hammer-only analysis
- `comprehensive_comeback_analysis.py` - Full analysis framework

### Data Tables:
- `complete_comeback_summary.csv` - Complete results table
- `hammer_comeback_summary.csv` - Hammer-only results
- `comeback_summary_by_deficit.csv` - Summary by deficit
- `comeback_by_deficit_and_phase.csv` - Breakdown by game phase

### Legacy Analysis:
- Various team-specific analysis scripts
- Probability tables and visualizations

## 🎯 Analysis Structure

**Columns in Summary Tables:**
- `End_Number` - Which end (1-10)
- `Deficit` - How many points behind
- `Has_Hammer` - Whether trailing team has hammer (Yes/No)  
- `Down_By` - Points behind (same as deficit)
- `Win_Percentage` - Comeback success rate
- `Sample_Size` - Number of scenarios
- `Wins` - Successful comebacks

## 💡 Key Insights

1. **Hammer advantage** is minimal for comeback scenarios
2. **Smaller deficits** (1-3 points) have reasonable comeback rates
3. **Sample sizes** are substantial, providing statistical confidence
4. **Psychological factors** may explain why hammer advantage disappears
5. Teams **without hammer** may play more aggressively when trailing

## 🏁 Game Structure

- **Standard curling**: 10 ends + extra ends (overtime)
- **Analysis covers**: Ends 1-10 with deficits up to 10 points
- **Data source**: Men's and Women's professional curling games

---

*🤖 Analysis generated with [Claude Code](https://claude.ai/code)*