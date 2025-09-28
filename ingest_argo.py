"""
ingest_argo.py
Fetch a small sample of ARGO profiles using argopy if available,
otherwise write a small fallback dataset to data/floats.parquet.
"""
import pathlib
OUT = pathlib.Path("data")
OUT.mkdir(exist_ok=True)

try:
    from argopy import DataFetcher
    import xarray as xr
    import pandas as pd

    print("argopy available — attempting to fetch a small region (may take a moment)...")
    ArgoSet = DataFetcher().region([-60, -50, -20, -10, 0, 2000])
    ds = ArgoSet.load().data

    rows = []
    if "N_PROF" in ds:
        n_profs = ds["N_PROF"].values
    else:
        n_profs = range(ds.dims.get("N_PROF", 0))
    for p in n_profs:
        sel = ds.sel(N_PROF=p)
        lon = float(sel.LONGITUDE.values) if "LONGITUDE" in sel else None
        lat = float(sel.LATITUDE.values) if "LATITUDE" in sel else None
        try:
            pres = sel.PRES.values
            temp = sel.TEMP.values
        except Exception:
            pres = None
            temp = None
        rows.append({
            "float_id": int(p),
            "lon": lon,
            "lat": lat,
            "n_levels": int(sel.PRES.size) if "PRES" in sel else None,
            "min_depth": float(pres.min()) if pres is not None else None,
            "max_depth": float(pres.max()) if pres is not None else None,
            "temp_profile": (temp.tolist() if temp is not None else None),
            "depths": (pres.tolist() if pres is not None else None),
        })
    import pandas as pd
    df = pd.DataFrame(rows)
    out_path = OUT / "floats.parquet"
    df.to_parquet(out_path, index=False)
    print(f"Saved {len(df)} profiles to {out_path}")
except Exception as e:
    print("Could not fetch with argopy (or argopy not installed). Creating fallback dataset. Error:", e)
    import pandas as pd
    sample = [
        {"float_id": 1, "lon": -55.0, "lat": -15.0, "n_levels": 5, "min_depth": 0.0, "max_depth": 1000.0,
         "temp_profile": [24.5, 20.1, 15.6, 10.2, 6.0], "depths": [0, 50, 200, 500, 1000]},
        {"float_id": 2, "lon": -54.1, "lat": -14.2, "n_levels": 5, "min_depth": 0.0, "max_depth": 800.0,
         "temp_profile": [25.1, 21.2, 16.1, 11.1, 7.3], "depths": [0, 40, 180, 480, 800]},
        {"float_id": 3, "lon": -52.7, "lat": -12.9, "n_levels": 5, "min_depth": 0.0, "max_depth": 1200.0,
         "temp_profile": [23.9, 19.5, 14.9, 9.8, 5.2], "depths": [0, 60, 220, 600, 1200]},
        {"float_id": 4, "lon": -53.5, "lat": -13.5, "n_levels": 5, "min_depth": 0.0, "max_depth": 900.0,
         "temp_profile": [24.0,20.0,15.0,10.0,6.5], "depths": [0,45,190,450,900]}
    ]
    df = pd.DataFrame(sample)
    out_path = OUT / "floats.parquet"
    df.to_parquet(out_path, index=False)
    print(f"Saved fallback {len(df)} profiles to {out_path}")
