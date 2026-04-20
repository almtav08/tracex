import json


with open("recommendations.json", "r") as f:
    recommendations = json.load(f)

print(recommendations["scenario_5"])