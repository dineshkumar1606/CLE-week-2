import io
import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"
st.set_page_config(page_title="Customer Segmentation", layout="centered")
st.title("Customer Segmentation Microservice")
st.caption("RFM Analysis + PowerTransformer/StandardScaler + K-Means + PCA (FastAPI)")

with st.sidebar:
    st.subheader("API Status")
    try:
        health = requests.get(f"{API_URL}/health", timeout=2).json()
        if health.get("model_loaded"):
            st.success("Connected & Model Ready")
    except requests.exceptions.RequestException:
        st.error("Backend Offline")

tab_single, tab_batch, tab_profiles = st.tabs(["Single Customer", "Batch CSV", "Segment Profiles"])

with tab_single:
    col1, col2, col3 = st.columns(3)
    recency = col1.number_input("Recency (days)", min_value=0, value=12)
    frequency = col2.number_input("Frequency (orders)", min_value=1, value=15)
    monetary = col3.number_input("Monetary ($)", min_value=0.01, value=2400.50)
    if st.button("Predict Segment", type="primary"):
        resp = requests.post(
            f"{API_URL}/segment/predict",
            json={"recency_days": recency, "frequency": frequency, "monetary_value": monetary},
            timeout=5,
        )
        if resp.status_code == 200:
            data = resp.json()
            st.subheader(f"{data['persona']} (Cluster {data['cluster_id']})")
            m1, m2, m3 = st.columns(3)
            m1.metric("Centroid Distance", data["confidence_distance"])
            m2.metric("PCA X", data["pca_coordinates"]["x"])
            m3.metric("PCA Y", data["pca_coordinates"]["y"])
            if data["is_outlier"]:
                st.warning("Outlier detected: customer is far from this cluster's centroid.")
            st.info(f"Recommended action: {data['recommended_action']}")
            prof_resp = requests.get(f"{API_URL}/segments/profiles", timeout=5)
            if prof_resp.status_code == 200:
                threshold = prof_resp.json()["outlier_threshold"]
                dist = data["confidence_distance"]
                st.write("#### Fit Check: Distance to Cluster Centroid")
                fig, ax = plt.subplots(figsize=(6, 1.8))
                color = "#d9534f" if data["is_outlier"] else "#2e8b57"
                ax.barh(["Customer Distance"], [dist], color=color, height=0.4)
                ax.axvline(threshold, color="red", linestyle="--", linewidth=2, label=f"95th Pct Threshold ({threshold})")
                ax.set_xlim(0, max(dist, threshold) * 1.25)
                ax.set_xlabel("Euclidean Distance in Scaled Space")
                ax.legend(loc="lower right")
                st.pyplot(fig)
        else:
            st.error(f"Error {resp.status_code}: {resp.text}")

with tab_batch:
    st.write("Upload a CSV with columns: `recency_days`, `frequency`, `monetary_value`")
    uploaded = st.file_uploader("Choose CSV file", type=["csv"])
    if uploaded and st.button("Run Batch Segmentation"):
        files = {"file": (uploaded.name, uploaded.getvalue(), "text/csv")}
        resp = requests.post(f"{API_URL}/segment/batch", files=files, timeout=30)
        if resp.status_code == 200:
            result_df = pd.read_csv(io.StringIO(resp.text))
            c1, c2 = st.columns(2)
            c1.metric("Total Customers Scored", len(result_df))
            c2.metric("Outliers Flagged", int(result_df["is_outlier"].sum()))
            st.write("#### Customers per Segment")
            persona_counts = result_df["persona"].value_counts()
            st.bar_chart(persona_counts)
            st.dataframe(result_df, use_container_width=True, hide_index=True)
            st.download_button("Download Segmented CSV", data=resp.text, file_name="segmented_customers.csv", mime="text/csv")
        else:
            st.error(f"Error {resp.status_code}: {resp.text}")

with tab_profiles:
    if st.button("Load Profiles"):
        resp = requests.get(f"{API_URL}/segments/profiles", timeout=5)
        if resp.status_code == 200:
            payload = resp.json()
            profiles_df = pd.DataFrame(payload["profiles"])
            st.caption(f"Outlier distance threshold (95th percentile): {payload['outlier_threshold']}")
            st.dataframe(profiles_df, use_container_width=True, hide_index=True)
            st.write("#### Average RFM Profile per Persona")
            fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
            metrics = [
                ("avg_recency_days", "Avg Recency (Days)\n(Lower is Better)", "#e07a5f"),
                ("avg_frequency", "Avg Frequency\n(Orders)", "#3d5a80"),
                ("avg_monetary_value", "Avg Spend ($)", "#2a9d8f"),
            ]
            for ax, (col, title, color) in zip(axes, metrics):
                ax.bar(profiles_df["persona"], profiles_df[col], color=color, edgecolor="black")
                ax.set_title(title, fontsize=10)
                ax.tick_params(axis="x", rotation=25, labelsize=8)
            plt.tight_layout()
            st.pyplot(fig)
        else:
            st.error(f"Error {resp.status_code}: {resp.text}")
