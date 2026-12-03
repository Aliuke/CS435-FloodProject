import geopandas as gpd

counties = gpd.read_file("data/raw/boundaries/tl_2024_us_county.shp")

#print(counties.shape)
#print(counties.columns.tolist())
#print(counties.crs)

COUNTY_FIPS = {
    "48015", "48039", "48071",
    "48157", "48167", "48201",
    "48291", "48339", "48473"
}

houston_counties = counties[counties["GEOID"].isin(COUNTY_FIPS)].copy()

#print(houston_counties[[ "GEOID", "NAME"]])

houston_counties = houston_counties[
    ["GEOID", "NAME", "geometry"]
].rename(columns={"GEOID": "county_fips", "NAME": "county_name"})

#print(houston_counties.head())

houston_counties.to_file("data/processed/houston_counties.gpkg", driver="GPKG")


