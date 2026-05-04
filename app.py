# ================================
# 1. IMPORT LIBRARIES
# ================================
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# ================================
# 2. APP TITLE
# ================================
st.title("🛍️ Mall Customer Segmentation App")
st.write("K-Means Clustering for Customer Segmentation")

# ================================
# 3. FILE UPLOAD
# ================================
uploaded_file = st.file_uploader("Upload Mall_Customers.csv", type=["csv"])

if uploaded_file is not None:
    
    df = pd.read_csv(uploaded_file)

    st.subheader("📊 Raw Data")
    st.write(df.head())

    # ================================
    # 4. DATA PREPROCESSING
    # ================================
    df = df.drop("CustomerID", axis=1)

    df['Gender'] = df['Gender'].map({'Male': 0, 'Female': 1})

    features = ['Gender', 'Age', 'Annual Income (k$)', 'Spending Score (1-100)']
    X = df[features]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ================================
    # 5. SELECT NUMBER OF CLUSTERS
    # ================================
    k = st.slider("Select number of clusters (K)", 2, 10, 3)

    # ================================
    # 6. APPLY K-MEANS
    # ================================
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    df['Cluster'] = kmeans.fit_predict(X_scaled)

    st.subheader("📌 Clustered Data")
    st.write(df.head())

    # ================================
    # 7. VISUALIZATION
    # ================================
    st.subheader("📈 Customer Segments")

    fig, ax = plt.subplots()

    for cluster in range(k):
        cluster_data = df[df['Cluster'] == cluster]
        ax.scatter(
            cluster_data['Annual Income (k$)'],
            cluster_data['Spending Score (1-100)'],
            label=f"Cluster {cluster}"
        )

    ax.set_xlabel("Annual Income")
    ax.set_ylabel("Spending Score")
    ax.set_title("Customer Segmentation")
    ax.legend()

    st.pyplot(fig)

    # ================================
    # 8. CLUSTER SUMMARY
    # ================================
    st.subheader("📊 Cluster Summary")

    summary = df.groupby('Cluster').mean()
    st.write(summary)

    # ================================
    # 9. DOWNLOAD RESULT
    # ================================
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        "📥 Download Clustered Data",
        data=csv,
        file_name='clustered_customers.csv',
        mime='text/csv'
    )

else:
    st.warning("Please upload a CSV file to proceed.")