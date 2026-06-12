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


# ─────────────────────────────────────────────────────────────
# comm.bcast — BROADCAST
#   El root transmite X_train, y_train y k a todos los procesos.
#   Cada worker necesita el training set completo para calcular
#   distancias dentro de su chunk de test.
# ─────────────────────────────────────────────────────────────
X_train = comm.bcast(X_train, root=0)
y_train = comm.bcast(y_train, root=0)
k       = comm.bcast(k,       root=0)


# ─────────────────────────────────────────────────────────────
# comm.scatter — SCATTER
#   El root divide X_test_chunks y envía una porción a cada
#   proceso. Cada worker recibe su 'local_X_test' (su chunk).
# ─────────────────────────────────────────────────────────────
local_X_test = comm.scatter(X_test_chunks, root=0)


# ─────────────────────────────────────────────────────────────
# NODOS INTERMEDIOS: cada worker ejecuta KNN sobre su chunk
#   Esta es la parte que corre EN PARALELO en todos los procesos.
#   El trabajo es idéntico al secuencial, pero solo sobre
#   local_X_test (fracción del test set).
# ─────────────────────────────────────────────────────────────
start_time = time.time()

local_preds = [knn_predict(x, X_train, y_train, k) for x in local_X_test]

end_time = time.time()
print(f"[rank {rank}] {len(local_preds)} predicciones en {end_time - start_time:.4f} sec")


# ─────────────────────────────────────────────────────────────
# comm.gather — GATHER
#   Cada worker envía su lista de predicciones al root.
#   El root recibe una lista de listas, una por proceso,
#   en el mismo orden que el Scatter original.
# ─────────────────────────────────────────────────────────────
all_preds = comm.gather(local_preds, root=0)


# ─────────────────────────────────────────────────────────────
# NODO FINAL (rank 0): ensambla resultados y evalúa
# ─────────────────────────────────────────────────────────────
if rank == 0:
    # Aplanar las predicciones de todos los workers
    y_pred = [p for chunk in all_preds for p in chunk]

    # Procesar el residuo (puntos que no entraron en el Scatter)
    if len(X_test_remain) > 0:
        remain_preds = [knn_predict(x, X_train, y_train, k) for x in X_test_remain]
        y_pred  = y_pred + remain_preds
        y_test  = np.concatenate([y_test_main, y_test_remain])
    else:
        y_test = y_test_main

    # Evaluación final — idéntica al código secuencial
    accuracy = np.mean(np.array(y_pred) == y_test)
    print(f"\nAccuracy: {accuracy:.4f}")

    import matplotlib.pyplot as plt

    # Visualizar 10 predicciones — igual que el código secuencial
    fig, axes = plt.subplots(2, 5, figsize=(10, 4))
    for i, ax in enumerate(axes.flat):
        ax.imshow(X_test[i].reshape(8, 8), cmap='gray')
        ax.set_title(f"Pred: {y_pred[i]}\nTrue: {y_test[i]}")
        ax.axis('off')
    plt.suptitle("Sample Predictions (Parallel KNN - MPI)")
    plt.tight_layout()
    plt.show()
