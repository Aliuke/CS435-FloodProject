import csv
from datetime import date, timedelta



with open("data/processed/noaa_flood_events.csv", "r") as f:
    cleaned_records = list(csv.DictReader(f))

'''multi_day_events = [
    row for row in cleaned_records
    if row["end_date"] != row["begin_date"]
]'''

#print(f"Multi-day events: {len(multi_day_events)}")

flood_days = set()

for row in cleaned_records:
    current_date = date.fromisoformat(row["begin_date"])
    end_date = date.fromisoformat(row["end_date"])

    while current_date <= end_date:
        flood_days.add((row["county_fips"], current_date))
        current_date += timedelta(days=1)

print(f"Unique flood days: {len(flood_days)}")

with open("data/processed/noaa_flood_days.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["county_fips", "date", "flood_today"])
    
    for fips, day in sorted(flood_days):
        writer.writerow([fips, day.isoformat(), 1])