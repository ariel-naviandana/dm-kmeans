import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load data
df = pd.read_csv("dataset_operasional_hub_logistik.csv")
X = df.drop(columns=["ID"])

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =========================
# ELBOW METHOD
# =========================
inertia = []
K_range = range(1, 6)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

# Plot Elbow
plt.figure()
plt.plot(K_range, inertia, marker='o')
plt.title("Elbow Method")
plt.xlabel("Jumlah Cluster (K)")
plt.ylabel("Inertia")
plt.savefig("elbow_method.png")
plt.show()