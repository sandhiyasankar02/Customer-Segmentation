import pandas as pd
import datetime as dt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("OnlineRetail.csv")

# -----------------------------
# Data Cleaning
# -----------------------------
df = df.dropna()

# Remove duplicate records
df = df.drop_duplicates()

# Remove cancelled invoices
df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]

# Remove invalid Quantity and UnitPrice
df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]

# -----------------------------
# Feature Engineering
# -----------------------------
df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

# Snapshot date for Recency
snapshot = df["InvoiceDate"].max() + dt.timedelta(days=1)

# -----------------------------
# RFM Analysis
# -----------------------------
rfm = df.groupby("CustomerID").agg({
    "InvoiceDate": lambda x: (snapshot - x.max()).days,
    "InvoiceNo": "count",
    "TotalPrice": "sum"
})

rfm.columns = ["Recency", "Frequency", "Monetary"]

# -----------------------------
# Additional Customer Metrics
# -----------------------------
avg_order = df.groupby("CustomerID")["TotalPrice"].mean()

rfm["AvgOrderValue"] = avg_order

rfm["CustomerValue"] = (
    rfm["Frequency"] *
    rfm["AvgOrderValue"]
)

# -----------------------------
# Standardization
# -----------------------------
scaler = StandardScaler()

rfm_scaled = scaler.fit_transform(
    rfm[
        [
            "Recency",
            "Frequency",
            "Monetary",
            "AvgOrderValue",
            "CustomerValue"
        ]
    ]
)

# -----------------------------
# K-Means Clustering
# -----------------------------
kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

rfm["Cluster"] = kmeans.fit_predict(rfm_scaled)

# -----------------------------
# Model Evaluation
# -----------------------------
score = silhouette_score(
    rfm_scaled,
    rfm["Cluster"]
)

print(f"\nSilhouette Score : {score:.3f}")

# -----------------------------
# Segment Labels
# -----------------------------
def label(cluster):

    if cluster == 0:
        return "VIP Customers"

    elif cluster == 1:
        return "Regular Customers"

    elif cluster == 2:
        return "New Customers"

    else:
        return "At Risk Customers"


rfm["Segment"] = rfm["Cluster"].apply(label)

# -----------------------------
# Cluster Summary
# -----------------------------
summary = rfm.groupby("Segment").agg({
    "Recency": "mean",
    "Frequency": "mean",
    "Monetary": "mean",
    "AvgOrderValue": "mean",
    "CustomerValue": "mean"
}).round(2)

print("\n========== Cluster Summary ==========\n")
print(summary)

summary.to_csv("cluster_summary.csv")

# -----------------------------
# Revenue by Segment
# -----------------------------
revenue = (
    rfm.groupby("Segment")["Monetary"]
    .sum()
    .round(2)
)

print("\n========== Revenue Contribution ==========\n")
print(revenue)

revenue.to_csv("segment_revenue.csv")

# -----------------------------
# Customers in Each Segment
# -----------------------------
print("\n========== Customers per Segment ==========\n")
print(rfm["Segment"].value_counts())

# -----------------------------
# Cluster Centers
# -----------------------------
centers = pd.DataFrame(
    scaler.inverse_transform(
        kmeans.cluster_centers_
    ),
    columns=[
        "Recency",
        "Frequency",
        "Monetary",
        "AvgOrderValue",
        "CustomerValue"
    ]
)

print("\n========== Cluster Centers ==========\n")
print(centers.round(2))

# -----------------------------
# Save Output
# -----------------------------
rfm.to_csv("rfm_output.csv", index=False)

print("\nrfm_output.csv created successfully.")
print("cluster_summary.csv created successfully.")
print("segment_revenue.csv created successfully.")
print("\nProject Completed Successfully!")
