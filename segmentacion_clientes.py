import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import pickle
import matplotlib.pyplot as plt

# Cargar datos
df = pd.read_csv("data/clientes.csv")

# Escalar datos
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

# PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# KMeans
kmeans = KMeans(n_clusters=4, random_state=1)
clusters = kmeans.fit_predict(X_pca)
df["cluster"] = clusters

# Mostrar gráfico con etiquetas
plt.figure(figsize=(8, 6))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters, cmap="viridis")
for i, txt in enumerate(clusters):
    plt.annotate(txt, (X_pca[i, 0], X_pca[i, 1]), fontsize=8, color='black')
plt.title("Clientes agrupados")
plt.xlabel("Componente 1")
plt.ylabel("Componente 2")
plt.grid(True)
plt.show()

# Guardar modelos
with open("modelo_kmeans.pkl", "wb") as f:
    pickle.dump(kmeans, f)
with open("pca_reductor.pkl", "wb") as f:
    pickle.dump(pca, f)

print("✅ Todo funcionó correctamente. Modelos guardados.")
