import csv
import gzip
from pathlib import Path
from collections import Counter
from pprint import pprint
from datetime import datetime
import pandas as pd


RAW_DATA_DIR = Path("data/raw/noaa")
PROCESSED_DATA_DIR = Path("data/processed")

COUNTY_FIPS = {
    "48015", "48039", "48071",
    "48157", "48167", "48201",
    "48291", "48339", "48473"
}

EVENT_TYPES = {"Flood", "Flash Flood"}

files = sorted(RAW_DATA_DIR.glob("*.csv.gz"))

print(f"Processing {len(files)} NOAA files...")

records = []

for file in files:
    with gzip.open(file, "rt", encoding="latin-1") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["STATE"] != "TEXAS":
                continue
            if row["CZ_TYPE"] != "C":
                continue
            if row["EVENT_TYPE"] not in EVENT_TYPES:
                continue

            fips = "48" + row["CZ_FIPS"].zfill(3)

            if fips not in COUNTY_FIPS:
                continue   

            records.append(row)

county_counts = Counter("48" + row["CZ_FIPS"].zfill(3) for row in records)

#print(f"Total flood events: {len(records)}")

#for fips, count in county_counts.items():
#    print(f"{fips}: {count} events")

cleaned_records = [
    {
      "event_id": row["EVENT_ID"],
      "county_fips": "48" + row["CZ_FIPS"].zfill(3),
      "county_name": row["CZ_NAME"],
      "event_type": row["EVENT_TYPE"],
      "begin_date": datetime.strptime(row["BEGIN_DATE_TIME"], "%d-%b-%y %H:%M:%S").date().isoformat(),
      "end_date": datetime.strptime(row["END_DATE_TIME"], "%d-%b-%y %H:%M:%S").date().isoformat(),
    }
    for row in records
]

event_ids = [row["event_id"] for row in cleaned_records]

#print(f"Total records: {len(cleaned_records)}")
#print(f"Unique events: {len(set(event_ids))}")

invalid_dates = [
    row for row in cleaned_records
    if row["begin_date"] > row["end_date"]
]

print(f"Invalid date records: {len(invalid_dates)}")

#pprint(cleaned_records[0])

output_file = PROCESSED_DATA_DIR / "noaa_flood_events.csv"

with open(output_file, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=cleaned_records[0].keys())
    writer.writeheader()
    writer.writerows(cleaned_records)

