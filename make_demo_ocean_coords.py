import pandas as pd
sample = [
    {"float_id": 1, "lat": 14.8, "lon": 90.2, "n_levels":5, "min_depth":0.0, "max_depth":1000.0,
     "temp_profile":[28.1,25.0,20.0,12.0,6.0], "depths":[0,50,200,500,1000]},
    {"float_id": 2, "lat": 15.5, "lon": 89.5, "n_levels":5, "min_depth":0.0, "max_depth":1200.0,
     "temp_profile":[27.5,24.2,19.1,11.0,5.0], "depths":[0,50,200,600,1200]},
    {"float_id": 3, "lat": 13.9, "lon": 91.0, "n_levels":5, "min_depth":0.0, "max_depth":800.0,
     "temp_profile":[28.7,25.6,21.1,13.2,7.0], "depths":[0,40,180,480,800]}
]
pd.DataFrame(sample).to_parquet("data/floats.parquet", index=False)
print("Wrote demo Bay-of-Bengal floats to data/floats.parquet")
print(pd.read_parquet("data/floats.parquet")[["float_id","lat","lon"]])
