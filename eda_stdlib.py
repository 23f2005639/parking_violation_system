import csv
from collections import Counter
from datetime import datetime
import json

file_path = 'jan to may police violation_anonymized791b166.csv'

top_locations = Counter()
top_hours = Counter()
violation_types = Counter()
days_of_week = Counter()
police_stations = Counter()

total_rows = 0
parsing_errors = 0

with open(file_path, mode='r', encoding='utf-8') as f:
    # Use csv.reader to handle quoted fields properly
    reader = csv.reader(f)
    header = next(reader)
    
    # map column name to index
    col_idx = {name: i for i, name in enumerate(header)}
    
    for row in reader:
        try:
            total_rows += 1
            if len(row) <= col_idx.get('created_datetime', 9):
                continue
            
            created_dt_str = row[col_idx['created_datetime']]
            viol_type = row[col_idx['violation_type']]
            pol_station = row[col_idx['police_station']]
            
            # Parse datetime
            # Example: 2023-11-20 00:28:46+00
            if created_dt_str and created_dt_str != 'NULL':
                try:
                    dt = datetime.strptime(created_dt_str[:19], '%Y-%m-%d %H:%M:%S')
                    top_hours[dt.hour] += 1
                    days_of_week[dt.strftime('%A')] += 1
                except ValueError:
                    pass
            
            violation_types[viol_type] += 1
            if pol_station and pol_station != 'NULL':
                police_stations[pol_station] += 1
                
        except Exception as e:
            parsing_errors += 1

print(f"Total Rows: {total_rows}")
print(f"Parsing Errors: {parsing_errors}")
print("\n--- Top 10 Hours ---")
for k, v in top_hours.most_common(10):
    print(f"Hour {k}: {v}")

print("\n--- Top 10 Police Stations ---")
for k, v in police_stations.most_common(10):
    print(f"{k}: {v}")

print("\n--- Violation Types ---")
for k, v in violation_types.most_common(10):
    print(f"{k}: {v}")

print("\n--- Days of Week ---")
for k, v in days_of_week.most_common(7):
    print(f"{k}: {v}")
