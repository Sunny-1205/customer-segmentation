import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# -------------------------------
# 📌 Load Data
# -------------------------------
df = pd.read_csv("data/customer_transactions.csv")

# Convert date column
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

# -------------------------------
# 📌 RFM Calculation
# -------------------------------
snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

rfm = df.groupby("CustomerID").agg({
    "InvoiceDate": lambda x: (snapshot_date - x.max()).days,
    "InvoiceNo": "count",
    "Amount": "sum"
})

rfm.columns = ["Recency", "Frequency", "Monetary"]

# -------------------------------
# 📌 Scaling
# -------------------------------
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm)

# -------------------------------
# 📌 KMeans Clustering
# -------------------------------
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)

rfm["Cluster"] = kmeans.fit_predict(rfm_scaled)

print("\nCluster Profiles:\n")
print(
    rfm.groupby("Cluster")
    [["Recency", "Frequency", "Monetary"]]
    .mean()
    .round(2)
)

cluster_map = {
    0: "High Value",
    1: "At Risk",
    2: "Regular Customers"
}

rfm["Segment"] = rfm["Cluster"].map(cluster_map)

print("\nRFM Table with Segments:\n")
print(rfm)

# VISUALIZATION 1: Customer Segments
plt.figure(figsize=(9, 6))

for segment in rfm["Segment"].unique():
    subset = rfm[rfm["Segment"] == segment]
    plt.scatter(
        subset["Frequency"],
        subset["Monetary"],
        label=segment,
        alpha=0.6
    )

plt.xlabel("Frequency")
plt.ylabel("Monetary")
plt.title("Customer Segmentation")
plt.legend()
plt.grid(True)
plt.savefig("visualizations/customer_segments.png", dpi=300, bbox_inches="tight")
plt.show()


# VISUALIZATION 2: Customer Distribution
plt.figure(figsize=(8, 5))

rfm["Segment"].value_counts().plot(kind="bar")

plt.xlabel("Customer Segment")
plt.ylabel("Number of Customers")
plt.title("Customer Distribution by Segment")
plt.xticks(rotation=0)
plt.grid(axis="y")
plt.savefig("visualizations/customer_distribution.png", dpi=300, bbox_inches="tight")
plt.show()


# VISUALIZATION 3: Average Monetary Value
plt.figure(figsize=(8, 5))

rfm.groupby("Segment")["Monetary"].mean().plot(kind="bar")

plt.xlabel("Customer Segment")
plt.ylabel("Average Monetary Value")
plt.title("Average Monetary Value by Segment")
plt.xticks(rotation=0)
plt.grid(axis="y")
plt.savefig("visualizations/average_monetary_value.png", dpi=300, bbox_inches="tight")
plt.show()