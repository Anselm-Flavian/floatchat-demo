# api.py - enhanced rule-based ocean query API (JSON-safe)
import re
import math
import os
import pathlib
import pickle
import numpy as np
import pandas as pd
import scipy.sparse
from flask import Flask, request, jsonify
from sklearn.metrics.pairwise import cosine_similarity

# --- config / data paths ---
DATA = pathlib.Path("data")
META_PKL = DATA / "meta.pkl"
DOC_MATRIX_NPZ = DATA / "doc_matrix.npz"

if not META_PKL.exists() or not DOC_MATRIX_NPZ.exists():
    raise SystemExit("Run index_vectors.py first to create data/meta.pkl and data/doc_matrix.npz")

# --- load artifacts ---
with open(META_PKL, "rb") as f:
    meta = pickle.load(f)
docs = meta["docs"]            # list[str] snippets for each float
df = meta["df"]                # pandas DataFrame containing float metadata and optional profiles
vectorizer = meta["vectorizer"]

doc_matrix = scipy.sparse.load_npz(DOC_MATRIX_NPZ)  # shape (n_docs, n_features)

app = Flask(__name__)

# ----------------- helpers -----------------

def make_json_safe(obj):
    """
    Recursively convert numpy / pandas objects into plain Python types that are JSON serializable.
    """
    if obj is None:
        return None
    if isinstance(obj, (str, bool, int, float)):
        return obj
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, (list, tuple, set)):
        return [make_json_safe(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): make_json_safe(v) for k, v in obj.items()}
    # Pandas / numpy special cases
    try:
        # pandas Series / Index
        if isinstance(obj, (pd.Series, pd.Index)):
            return [make_json_safe(x) for x in obj.tolist()]
        if isinstance(obj, pd.Timestamp):
            return str(obj)
        # numpy arrays already handled above
    except Exception:
        pass
    # fallback: try to convert to Python scalar
    try:
        return obj.tolist()
    except Exception:
        try:
            return str(obj)
        except Exception:
            return None

def haversine(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(math.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = math.sin(dlat/2.0)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2.0)**2
    c = 2 * math.asin(math.sqrt(a))
    R = 6371.0
    return R * c

def find_nearest_float(lat, lon, candidates_df=None):
    cand = (candidates_df if candidates_df is not None else df).dropna(subset=["lat", "lon"]).reset_index(drop=True)
    if cand.shape[0] == 0:
        return None, None, None
    dists = cand.apply(lambda r: haversine(lon, lat, float(r["lon"]), float(r["lat"])), axis=1)
    min_idx = int(dists.idxmin())
    row = cand.loc[min_idx].to_dict()
    distance_km = float(dists.loc[min_idx])
    # Ensure any arrays in row are converted to lists when returned
    profile = {
        "float_id": int(row.get("float_id", -1)),
        "lat": float(row.get("lat")) if row.get("lat") is not None else None,
        "lon": float(row.get("lon")) if row.get("lon") is not None else None,
        "distance_km": distance_km,
        "temp_profile": make_json_safe(row.get("temp_profile", None)),
        "depths": make_json_safe(row.get("depths", None)),
        "n_levels": int(row.get("n_levels")) if row.get("n_levels") is not None else None,
        "min_depth": float(row.get("min_depth")) if row.get("min_depth") is not None else None,
        "max_depth": float(row.get("max_depth")) if row.get("max_depth") is not None else None
    }
    return profile, min_idx, distance_km

def tfidf_retrieval(query, k=5):
    qvec = vectorizer.transform([query])
    sims = cosine_similarity(qvec, doc_matrix).flatten()
    idx_sorted = np.argsort(-sims)[:k]
    results = []
    snippets = []
    for idx in idx_sorted:
        snippets.append(docs[int(idx)])
        row = df.loc[int(idx)].to_dict()
        results.append({
            "float_id": int(row.get("float_id", -1)),
            "lat": float(row.get("lat", 0.0)) if row.get("lat") is not None else None,
            "lon": float(row.get("lon", 0.0)) if row.get("lon") is not None else None,
            "score": float(sims[int(idx)])
        })
    return results, snippets, idx_sorted, sims[idx_sorted]

# Regex patterns & simple parsers (same as before)
coord_pair_re = re.compile(r"(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)")
float_id_re = re.compile(r"float\s*#?\s*([0-9]+)", re.IGNORECASE)
range_lat_re = re.compile(r"lat(?:itude)?\s*(?:between)?\s*([-\d.]+)\s*(?:and|to|-)\s*([-\d.]+)", re.IGNORECASE)
range_lon_re = re.compile(r"lon(?:gitude)?\s*(?:between)?\s*([-\d.]+)\s*(?:and|to|-)\s*([-\d.]+)", re.IGNORECASE)
box_re = re.compile(r"between\s*lat(?:itude)?\s*([-\d.]+)\s*(?:and|,)\s*([-\d.]+)\s*and\s*lon(?:gitude)?\s*([-\d.]+)\s*(?:and|,)\s*([-\d.]+)", re.IGNORECASE)
threshold_re = re.compile(r"(max\s+depth|depth|max_depth|levels|n_levels|temp|temperature)\s*(?:is|of|are)?\s*(?:>|>=|<|<=|above|below|greater than|less than)?\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
comp_re = re.compile(r"(?:>=|<=|>|<|above|below|greater than|less than)")

def parse_thresholds(q):
    matches = threshold_re.findall(q)
    out = []
    for m in matches:
        field_raw = m[0].lower().strip()
        val = float(m[1])
        if "max" in field_raw:
            field = "max_depth"
        elif "level" in field_raw:
            field = "n_levels"
        elif "temp" in field_raw:
            field = "temp_profile"
        else:
            field = "depth"
        snippet_start = q.lower().find(m[0].lower())
        snippet = q[snippet_start:snippet_start+40]
        op_match = comp_re.search(snippet)
        if op_match:
            op = op_match.group(0)
            if op in ["above", "greater than"]:
                op = ">"
            elif op in ["below", "less than"]:
                op = "<"
        else:
            op = ">"
        out.append((field, op, val))
    return out

def filter_by_thresholds(df_in, thresholds):
    df2 = df_in.copy()
    for (field, op, val) in thresholds:
        if field == "max_depth":
            if op in [">", ">=", "above", "greater than"]:
                df2 = df2[df2["max_depth"].notnull() & (df2["max_depth"] >= val)]
            else:
                df2 = df2[df2["max_depth"].notnull() & (df2["max_depth"] <= val)]
        elif field == "n_levels":
            if op in [">", ">="]:
                df2 = df2[df2["n_levels"].notnull() & (df2["n_levels"] >= val)]
            else:
                df2 = df2[df2["n_levels"].notnull() & (df2["n_levels"] <= val)]
        elif field == "temp_profile":
            def temp_ok(r):
                arr = r.get("temp_profile", None)
                if not arr:
                    return False
                try:
                    return any([float(x) >= val for x in arr])
                except Exception:
                    return False
            if op in [">", ">=", "above"]:
                df2 = df2[df2.apply(temp_ok, axis=1)]
            else:
                def temp_ok_lt(r):
                    arr = r.get("temp_profile", None)
                    if not arr:
                        return False
                    try:
                        return any([float(x) <= val for x in arr])
                    except Exception:
                        return False
                df2 = df2[df2.apply(temp_ok_lt, axis=1)]
        else:
            if field in df2.columns:
                if op in [">", ">="]:
                    df2 = df2[df2[field] >= val]
                else:
                    df2 = df2[df2[field] <= val]
    return df2

# Interpret & execute (same logic as before) -------------------------------
def interpret_and_execute(query, top_k=5):
    q = query.strip().lower()
    response = {"answer": "", "found_floats": [], "snippets": []}

    # coordinate pair detection
    m = coord_pair_re.search(query)
    if m:
        v1 = float(m.group(1)); v2 = float(m.group(2))
        if abs(v1) <= 90 and abs(v2) <= 180:
            lat, lon = v1, v2
        elif abs(v2) <= 90 and abs(v1) <= 180:
            lat, lon = v2, v1
        else:
            lat, lon = v1, v2
        profile, idx, dist = find_nearest_float(lat, lon)
        if profile:
            response["profile"] = profile
            response["found_floats"] = [ { "float_id": profile["float_id"], "lat": profile["lat"], "lon": profile["lon"], "distance_km": profile["distance_km"] } ]
            response["answer"] = f"Nearest float to ({lat},{lon}) is {profile['float_id']} at ({profile['lat']},{profile['lon']}); distance {profile['distance_km']:.2f} km."
            results, snippets, idxs, scores = tfidf_retrieval(query, k=top_k)
            response["snippets"] = snippets
            return response

    # float id
    m_id = float_id_re.search(query)
    if m_id:
        fid = int(m_id.group(1))
        row_match = df[df["float_id"] == fid]
        if row_match.shape[0] == 0:
            response["answer"] = f"No float with id {fid} found in dataset."
            return response
        row = row_match.iloc[0].to_dict()
        profile = {
            "float_id": int(row.get("float_id", fid)),
            "lat": float(row.get("lat")) if row.get("lat") is not None else None,
            "lon": float(row.get("lon")) if row.get("lon") is not None else None,
            "distance_km": 0.0,
            "temp_profile": make_json_safe(row.get("temp_profile", None)),
            "depths": make_json_safe(row.get("depths", None))
        }
        response["profile"] = profile
        response["answer"] = f"Profile for float {fid} returned."
        return response

    # box query
    box_m = box_re.search(query)
    if box_m:
        lat1, lat2 = float(box_m.group(1)), float(box_m.group(2))
        lon1, lon2 = float(box_m.group(3)), float(box_m.group(4))
        lat_min, lat_max = min(lat1, lat2), max(lat1, lat2)
        lon_min, lon_max = min(lon1, lon2), max(lon1, lon2)
        df2 = df.copy()
        df2 = df2[df2["lat"].between(lat_min, lat_max) & df2["lon"].between(lon_min, lon_max)]
        if df2.shape[0] == 0:
            response["answer"] = f"No floats found in box lat[{lat_min},{lat_max}] lon[{lon_min},{lon_max}]."
            return response
        df2s = df2.sort_values(by="max_depth", ascending=False).reset_index(drop=True)
        found = []
        for _, row in df2s.head(top_k).iterrows():
            found.append({
                "float_id": int(row["float_id"]),
                "lat": float(row["lat"]),
                "lon": float(row["lon"]),
                "max_depth": float(row["max_depth"]) if row["max_depth"] is not None else None
            })
        response["found_floats"] = found
        response["answer"] = f"Found {len(df2)} floats in the requested box; returning top {min(top_k, len(found))} by max_depth."
        _, snippets, _, _ = tfidf_retrieval(query, k=top_k)
        response["snippets"] = snippets
        return response

    # lat/lon ranges
    lat_m = range_lat_re.search(query)
    lon_m = range_lon_re.search(query)
    if lat_m or lon_m:
        df2 = df.copy()
        if lat_m:
            a, b = float(lat_m.group(1)), float(lat_m.group(2))
            df2 = df2[df2["lat"].between(min(a,b), max(a,b))]
        if lon_m:
            a, b = float(lon_m.group(1)), float(lon_m.group(2))
            df2 = df2[df2["lon"].between(min(a,b), max(a,b))]
        if df2.shape[0] == 0:
            response["answer"] = "No floats match the specified ranges."
            return response
        found = []
        for _, row in df2.head(top_k).iterrows():
            found.append({"float_id": int(row["float_id"]), "lat": float(row["lat"]), "lon": float(row["lon"]), "max_depth": float(row["max_depth"]) if row.get("max_depth") is not None else None})
        response["found_floats"] = found
        response["answer"] = f"Found {len(df2)} floats matching your range; returning top {min(top_k,len(found))}."
        _, snippets, _, _ = tfidf_retrieval(query, k=top_k)
        response["snippets"] = snippets
        return response

    # thresholds
    thresholds = parse_thresholds(query)
    if thresholds:
        df_filtered = filter_by_thresholds(df, thresholds)
        if df_filtered.shape[0] == 0:
            response["answer"] = "No floats match the requested threshold filters."
            return response
        df_sorted = df_filtered.sort_values(by="max_depth", ascending=False).reset_index(drop=True)
        found = []
        for _, row in df_sorted.head(top_k).iterrows():
            found.append({
                "float_id": int(row["float_id"]),
                "lat": float(row["lat"]) if row.get("lat") is not None else None,
                "lon": float(row["lon"]) if row.get("lon") is not None else None,
                "max_depth": float(row.get("max_depth")) if row.get("max_depth") is not None else None
            })
        response["found_floats"] = found
        response["answer"] = f"Found {len(df_filtered)} floats matching threshold(s); returning top {min(top_k,len(found))}."
        _, snippets, _, _ = tfidf_retrieval(query, k=top_k)
        response["snippets"] = snippets
        return response

    # deepest / aggregate
    if "deepest" in query or "maximum depth" in query or "largest max depth" in query or "which float has the deepest" in query:
        df_has = df[df["max_depth"].notnull()].copy()
        if df_has.shape[0] == 0:
            response["answer"] = "No max_depth information available for floats in dataset."
            return response
        row = df_has.loc[df_has["max_depth"].idxmax()]
        response["found_floats"] = [{
            "float_id": int(row["float_id"]),
            "lat": float(row["lat"]),
            "lon": float(row["lon"]),
            "max_depth": float(row["max_depth"])
        }]
        response["answer"] = f"Deepest float is {int(row['float_id'])} with max_depth={float(row['max_depth']):.1f} m at ({float(row['lat'])},{float(row['lon'])})."
        _, snippets, _, _ = tfidf_retrieval(query, k=top_k)
        response["snippets"] = snippets
        return response

    # nearest to a float
    m_nearest_to = re.search(r"nearest to float\s*#?\s*([0-9]+)", query)
    if m_nearest_to:
        fid = int(m_nearest_to.group(1))
        row_match = df[df["float_id"] == fid]
        if row_match.shape[0] == 0:
            response["answer"] = f"No float {fid} found."
            return response
        base_row = row_match.iloc[0]
        base_lat, base_lon = float(base_row["lat"]), float(base_row["lon"])
        cand = df[df["float_id"] != fid].dropna(subset=["lat","lon"]).reset_index(drop=True)
        if cand.shape[0] == 0:
            response["answer"] = "No other floats to compare."
            return response
        dists = cand.apply(lambda r: haversine(base_lon, base_lat, float(r["lon"]), float(r["lat"])), axis=1)
        min_idx = int(dists.idxmin())
        row = cand.loc[min_idx]
        response["found_floats"] = [{"float_id": int(row["float_id"]), "lat": float(row["lat"]), "lon": float(row["lon"]), "distance_km": float(dists.loc[min_idx])}]
        response["answer"] = f"Nearest float to {fid} is {int(row['float_id'])} at distance {float(dists.loc[min_idx]):.2f} km."
        _, snippets, _, _ = tfidf_retrieval(query, k=top_k)
        response["snippets"] = snippets
        return response

    # fallback TF-IDF
    results, snippets, idxs, scores = tfidf_retrieval(query, k=top_k)
    response["found_floats"] = results
    response["snippets"] = snippets
    if len(results) == 0:
        response["answer"] = "No relevant floats found for the query."
    else:
        response["answer"] = f"Returned top {len(results)} floats matching the query (TF-IDF fallback)."
    return response

# Flask endpoints ----------------------------------------------------------
@app.route("/query", methods=["POST"])
def query_route():
    body = request.get_json() or {}
    q = body.get("q", "")
    if not q or not str(q).strip():
        return jsonify({"error": "Please provide a query in JSON like {'q': 'show floats near -15,-55'}"}), 400
    try:
        k = int(body.get("k", 5))
    except Exception:
        k = 5
    resp = interpret_and_execute(q, top_k=k)
    # convert to JSON-safe types
    resp_safe = make_json_safe(resp)
    return jsonify(resp_safe)

@app.route("/profile", methods=["POST"])
def profile_route():
    body = request.get_json() or {}
    lat = body.get("lat", None)
    lon = body.get("lon", None)
    if lat is None or lon is None:
        return jsonify({"error": "Provide lat and lon in JSON body, e.g. {'lat': -15.0, 'lon': -55.0}"}), 400
    try:
        lat = float(lat); lon = float(lon)
    except Exception:
        return jsonify({"error": "lat and lon must be numeric"}), 400
    profile, idx, dist = find_nearest_float(lat, lon)
    if profile is None:
        return jsonify({"error": "No floats with lat/lon available in dataset"}), 404
    return jsonify(make_json_safe({"profile": profile}))

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)
