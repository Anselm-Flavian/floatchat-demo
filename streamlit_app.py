"""
streamlit_app.py
Simple UI to ask questions to the Flask API and show the returned float coordinates on a map.
Uses scatter_geo to avoid mapbox deprecation.
"""
import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="FloatChat Demo")
st.title("FloatChat — ARGO demo (prototype)")

API_URL = st.text_input("API URL", value="http://localhost:8000/query")

q = st.text_input("Ask a question about floats (example: 'show floats near -15,-55 with deep cold temps')")

if st.button("Ask"):
    if not q.strip():
        st.warning("Write a query first")
    else:
        try:
            resp = requests.post(API_URL, json={"q": q}).json()
        except Exception as e:
            st.error(f"Failed to call API: {e}")
            st.stop()

        st.subheader("Answer")
        st.write(resp.get("answer", ""))

        found = resp.get("found_floats", [])
        if found:
            df = pd.DataFrame(found)
            st.subheader("Top matched floats")
            st.dataframe(df)
            try:
                # Use scatter_geo which is broadly supported without Mapbox token
                fig = px.scatter_geo(df, lat="lat", lon="lon", hover_name="float_id", projection="natural earth")
                fig.update_layout(height=450, margin={"t":0,"b":0,"l":0,"r":0})
                st.plotly_chart(fig)
            except Exception:
                st.write("Could not render map; here are coordinates:")
                st.table(df[["float_id","lat","lon","score"]])
        else:
            st.info("No floats returned by retriever.")
