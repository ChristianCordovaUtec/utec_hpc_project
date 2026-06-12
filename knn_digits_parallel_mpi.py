from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from collections import Counter
from mpi4py import MPI          # Libreria MPI para Python
import numpy as np
import time


# ─────────────────────────────────────────────────────────────
# Inicializar el entorno MPI
#   comm  : comunicador global (todos los procesos)
#   rank  : identificador de este proceso (0, 1, 2, ...)
#   size  : cantidad total de procesos lanzados
# ─────────────────────────────────────────────────────────────
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()


# ─────────────────────────────────────────────────────────────
# Funciones base — sin cambios respecto al código secuencial
# ─────────────────────────────────────────────────────────────
def euclidean_distance(a, b):
    return np.sqrt(np.sum((a - b) ** 2))

def knn_predict(test_point, X_train, y_train, k):
    distances = [euclidean_distance(test_point, x) for x in X_train]
    k_indices = np.argsort(distances)[:k]
    k_labels = [y_train[i] for i in k_indices]
    most_common = Counter(k_labels).most_common(1)
    return most_common[0][0]


# ─────────────────────────────────────────────────────────────
# NODO RAÍZ (rank 0): carga datos y prepara los chunks
#   Solo el proceso 0 carga el dataset y hace el split.
#   El resto espera hasta recibir los datos via Bcast/Scatter.
# ─────────────────────────────────────────────────────────────
if rank == 0:
    digits = load_digits()
    X_train, X_test, y_train, y_test = train_test_split(
        digits.data, digits.target, test_size=0.2, random_state=42
    )

    k = 3

    # Ajustar X_test para que sea divisible entre 'size'
    # Los puntos sobrantes se procesan al final en el root
    n_usable = (len(X_test) // size) * size
    X_test_main   = X_test[:n_usable]       # se distribuye entre workers
    X_test_remain = X_test[n_usable:]       # residuo: lo resuelve root solo
    y_test_main   = y_test[:n_usable]
    y_test_remain = y_test[n_usable:]

    # Dividir X_test_main en 'size' chunks iguales para Scatter
    # Shape: (size, chunk_size, n_features)
    X_test_chunks = X_test_main.reshape(size, -1, X_test.shape[1])

    print(f"\n[root] Procesos      : {size}")
    print(f"[root] Train size    : {X_train.shape[0]}")
    print(f"[root] Test size     : {X_test.shape[0]} "
          f"({n_usable} distribuidos + {len(X_test_remain)} residuo)")
    print(f"[root] Chunk/proceso : {X_test_chunks.shape[1]}\n")

else:
    # Workers no tienen datos aún; se inicializan en None
    X_train       = None
    y_train       = None
    X_test_chunks = None
    k             = None


# ─── TODO: agregar directivas como: comm.bcast, comm.scatter, comm.gather 
# Medir tiempo de ejecución
start_time = time.time()

# Realizar predicciones
y_pred = [knn_predict(x, X_train, y_train, k) for x in X_test]

# Evaluar
accuracy = np.mean(y_pred == y_test)
end_time = time.time()

print(f"Accuracy: {accuracy:.4f}")
print(f"Execution time (sequential): {end_time - start_time:.4f} sec")

import matplotlib.pyplot as plt
# Visualize 10 predictions
fig, axes = plt.subplots(2, 5, figsize=(10, 4))
for i, ax in enumerate(axes.flat):
    ax.imshow(X_test[i].reshape(8, 8), cmap='gray')
    ax.set_title(f"Pred: {y_pred[i]}\nTrue: {y_test[i]}")
    ax.axis('off')
plt.suptitle("Sample Predictions (Sequential KNN)")
plt.tight_layout()
plt.show()
