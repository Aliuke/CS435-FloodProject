#!/bin/bash
set -euo pipefail

BASE_URL="https://data.prism.oregonstate.edu/time_series/us/an/4km"
RAW_DIR="data/raw/prism"

for year in {2000..2024}; do
    for var in ppt tmean; do
        echo "Downloading $var for $year"

        url="$BASE_URL/$var/daily/$year"

        manifest=$(curl -fsSL "$url" |
            grep -oE "prism_${var}_us_25m_[0-9]{8}\.zip" |
            sort -u)

        while read -r file; do
            day="${file%.zip}"
            day="${day##*_}"
            target="$RAW_DIR/${var}_${day}.zip"

            [ -s "$target" ] && continue

            curl -fSL --retry 3 --retry-delay 60 --connect-timeout 30 --max-time 300 "$url/$file" -o "$target.part"
            mv "$target.part" "$target"

            sleep 2
        done <<< "$manifest"
    done
done