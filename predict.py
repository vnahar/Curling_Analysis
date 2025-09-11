import pandas as pd
import pickle

with open('curling_model.pkl', 'rb') as f:
    model = pickle.load(f)

new_scenario = pd.DataFrame([{
    'End_Number': 8,
    'Score_Difference': -1,
    'Has_Hammer': 1,  
    'Team_ELO': 1550,
    'Opponent_ELO': 1600,
    'ELO_Difference': -50
}])
probabilities = model.predict_proba(new_scenario)
win_percentage = probabilities[0][1] * 100

print(f"The predicted win probability is: {win_percentage:.2f}%")