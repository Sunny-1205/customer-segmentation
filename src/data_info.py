from sklearn.metrics import silhouette_score
from segmentation import rfm,rfm_scaled
import pandas as pd
from segmentation import df
print("Customers:", len(rfm))

sizes = rfm["Cluster"].value_counts()        
print(pd.DataFrame({"customers": sizes,
                    "share_%": (sizes / len(rfm) * 100).round(1)}))

print(rfm.groupby("Cluster")[["Recency", "Frequency", "Monetary"]].mean().round(1))

print("Silhouette score:", round(silhouette_score(rfm_scaled, rfm["Cluster"]), 3))

# 1. Check frequency calculation
frequency_check = df.groupby("CustomerID").agg(
    Row_Count=("InvoiceNo", "count"),
    Unique_Invoices=("InvoiceNo", "nunique")
)

print("Customers:", len(frequency_check))

print(
    "Customers where row count differs from invoice count:",
    (frequency_check["Row_Count"] !=
     frequency_check["Unique_Invoices"]).sum()
)

print("\nAverage row count:")
print(frequency_check["Row_Count"].mean())

print("\nAverage unique invoices:")
print(frequency_check["Unique_Invoices"].mean())


# 2. Inspect actual cluster profiles
print("\nCLUSTER PROFILES")

print(
    rfm.groupby("Cluster")[
        ["Recency", "Frequency", "Monetary"]
    ].mean().round(2)
)

# 3. Inspect cluster sizes
print("\nCLUSTER SIZES")

print(rfm["Cluster"].value_counts().sort_index())



from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import pandas as pd

results = []

for k in range(2, 9):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(rfm_scaled)

    silhouette = silhouette_score(
        rfm_scaled,
        labels
    )

    results.append({
        "Clusters": k,
        "Inertia": round(model.inertia_, 2),
        "Silhouette Score": round(silhouette, 3)
    })

results_df = pd.DataFrame(results)

print(results_df)
