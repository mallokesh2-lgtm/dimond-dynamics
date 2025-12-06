import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------
# Load Models & Data
# -------------------------
with open("diamond_price_model.pkl", "rb") as f:
    price_model = pickle.load(f)

with open("diamond_kmeans_model.pkl", "rb") as f:
    cluster_model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# Cluster names mapping
cluster_name_dict = {
    0: "Affordable Small Diamonds",
    1: "Mid-range Balanced Diamonds",
    2: "Premium Heavy Diamonds"
}

# -------------------------
# Streamlit App Layout
# -------------------------
st.set_page_config(page_title="💎 Diamond Dynamics", layout="wide")
st.title("💎 Diamond Dynamics Web App")
st.markdown("Predict **diamond price** and **market segment** with interactive PCA visualization.")

# -------------------------
# Sidebar User Input
# -------------------------
st.sidebar.header("Input Diamond Features")
def user_input_features():
    carat = st.sidebar.number_input("Carat", min_value=0.01, max_value=5.0, value=0.5, step=0.01)
    x = st.sidebar.number_input("X (length mm)", min_value=0.0, max_value=20.0, value=5.0, step=0.01)
    y = st.sidebar.number_input("Y (width mm)", min_value=0.0, max_value=20.0, value=5.0, step=0.01)
    z = st.sidebar.number_input("Z (depth mm)", min_value=0.0, max_value=20.0, value=3.0, step=0.01)

    cut = st.sidebar.selectbox("Cut", ["Ideal", "Premium", "Very Good", "Good", "Fair"])
    color = st.sidebar.selectbox("Color", ["D","E","F","G","H","I","J"])
    clarity = st.sidebar.selectbox("Clarity", ["IF","VVS1","VVS2","VS1","VS2","SI1","SI2","I1"])

    data = {
        "carat": carat,
        "x": x,
        "y": y,
        "z": z,
        "cut": cut,
        "color": color,
        "clarity": clarity
    }
    return pd.DataFrame(data, index=[0])

input_df = user_input_features()

# -------------------------
# Encode categorical features
# -------------------------
def encode_input(df):
    le_cut = LabelEncoder()
    le_color = LabelEncoder()
    le_clarity = LabelEncoder()

    le_cut.fit(["Ideal", "Premium", "Very Good", "Good", "Fair"])
    le_color.fit(["D","E","F","G","H","I","J"])
    le_clarity.fit(["IF","VVS1","VVS2","VS1","VS2","SI1","SI2","I1"])

    df['cut'] = le_cut.transform(df['cut'])
    df['color'] = le_color.transform(df['color'])
    df['clarity'] = le_clarity.transform(df['clarity'])
    return df

input_encoded = encode_input(input_df.copy())

# -------------------------
# Price Prediction
# -------------------------
if st.button("Predict Price 💰"):
    price_pred = price_model.predict(input_encoded)
    st.success(f"Predicted Diamond Price: ₹ {price_pred[0]:,.2f}")

# -------------------------
# Market Segment Prediction
# -------------------------
if st.button("Predict Market Segment 💎"):
    # Scale for clustering
    X_scaled = scaler.transform(input_encoded)
    cluster_pred = cluster_model.predict(X_scaled)
    cluster_num = cluster_pred[0]
    cluster_name = cluster_name_dict.get(cluster_num, "Unknown Cluster")

    st.info(f"Cluster Number: {cluster_num}")
    st.success(f"Cluster Name: {cluster_name}")

    # -------------------------
    # PCA 2D Visualization
    # -------------------------
    st.subheader("Cluster Visualization (PCA)")

    # For visualization, use sample from cluster model training (or recreate)
    # Here, we'll simulate by using KMeans cluster centers for plotting
    cluster_centers = cluster_model.cluster_centers_

    pca = PCA(n_components=2)
    pca_transformed = pca.fit_transform(cluster_centers)

    # Transform user input too
    user_pca = pca.transform(X_scaled)

    # Plot
    plt.figure(figsize=(8,6))
    for i, name in cluster_name_dict.items():
        plt.scatter(pca_transformed[i,0], pca_transformed[i,1], label=name, s=200, alpha=0.7)

    # Highlight user input
    plt.scatter(user_pca[0,0], user_pca[0,1], color='black', marker='X', s=150, label="Your Diamond")

    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    plt.title("Diamond Clusters (2D PCA)")
    plt.legend()
    st.pyplot(plt)
