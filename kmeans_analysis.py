import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("dataset_operasional_hub_logistik.csv")

# Pisahkan fitur dan ID
X = df.drop(columns=["ID"])

# =========================
# KMEANS TANPA SCALING
# =========================
kmeans_raw = KMeans(n_clusters=2, random_state=42)
df["Cluster_Raw"] = kmeans_raw.fit_predict(X)

# =========================
# KMEANS DENGAN SCALING
# =========================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans_scaled = KMeans(n_clusters=2, random_state=42)
df["Cluster_Scaled"] = kmeans_scaled.fit_predict(X_scaled)

# =========================
# OUTPUT TABEL
# =========================
print("\n=== PERBANDINGAN CLUSTER ===")
print(df[["ID", "Cluster_Raw", "Cluster_Scaled"]])

# Simpan ke CSV hasil
df.to_csv("hasil_clustering_perbandingan.csv", index=False)

# =========================
# VISUALISASI
# =========================

# TANPA SCALING
plt.figure()
plt.scatter(df["Volume_Barang"], df["Jarak_Km"], c=df["Cluster_Raw"])
plt.title("Cluster Tanpa Scaling")
plt.xlabel("Volume Barang")
plt.ylabel("Jarak (Km)")
plt.savefig("cluster_tanpa_scaling.png")

# DENGAN SCALING
plt.figure()
plt.scatter(df["Volume_Barang"], df["Jarak_Km"], c=df["Cluster_Scaled"])
plt.title("Cluster Dengan Scaling")
plt.xlabel("Volume Barang")
plt.ylabel("Jarak (Km)")
plt.savefig("cluster_dengan_scaling.png")

plt.show()