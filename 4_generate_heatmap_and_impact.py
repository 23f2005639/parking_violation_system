import pandas as pd
import folium
from folium.plugins import HeatMap

# Load the data we preprocessed earlier
FILE_PATH = 'jan to may police violation_anonymized791b166.csv'
df = pd.read_csv(FILE_PATH, low_memory=False)
df = df.dropna(subset=['latitude', 'longitude'])

# 1. Create a Proactive "Congestion Impact Score"
# In the real world, 10 cars parked illegally at 3 AM has NO impact on traffic.
# 10 cars parked illegally at 9 AM at a major junction causes massive congestion.
# We will create a mathematical formula to represent this impact.

df['created_datetime'] = pd.to_datetime(df['created_datetime'], errors='coerce')
df['datetime_ist'] = df['created_datetime'] + pd.Timedelta(hours=5, minutes=30)
df['hour'] = df['datetime_ist'].dt.hour

def calculate_impact_score(row):
    # Base score is 1 per violation
    score = 1.0
    
    # Multiplier 1: Rush Hour (Congestion impact is 3x worse)
    if (8 <= row['hour'] <= 11) or (17 <= row['hour'] <= 20):
        score *= 3.0
        
    # Multiplier 2: Junction Proximity (Chokepoints)
    if pd.notna(row['junction_name']) and "No Junction" not in str(row['junction_name']):
        score *= 2.0
        
    # Multiplier 3: Main Road vs Footpath
    if "MAIN ROAD" in str(row['violation_type']):
        score *= 1.5
        
    return score

print("Calculating Congestion Impact Scores...")
df['congestion_impact_score'] = df.apply(calculate_impact_score, axis=1)

# 2. Generate an Interactive Enforcement Heatmap
print("Generating Interactive Heatmap...")
# Center the map on Bengaluru (average coordinates)
center_lat = df['latitude'].mean()
center_lon = df['longitude'].mean()
m = folium.Map(location=[center_lat, center_lon], zoom_start=12, tiles='CartoDB dark_matter')

# We'll take a sample of 20,000 highly impactful violations for the visual
heat_data = df.sort_values(by='congestion_impact_score', ascending=False).head(20000)
heat_data_list = [[row['latitude'], row['longitude'], row['congestion_impact_score']] for index, row in heat_data.iterrows()]

HeatMap(heat_data_list, radius=15, blur=10, max_zoom=1).add_to(m)

map_filename = 'Proactive_Enforcement_Heatmap.html'
m.save(map_filename)
print(f"✅ Success! Open {map_filename} in your web browser to view the heatmap.")
