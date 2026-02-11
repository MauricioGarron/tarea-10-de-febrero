import numpy as np
import os

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def cargar_mis_pesos(nombre="mis_pesos.npz"):
    if not os.path.exists(nombre):
        print("No existe el archivo de pesos. Entrena el modelo primero.")
        return None
    
    data = np.load(nombre)
    thetas = []
    i = 0
    while f"arr_{i}" in data:
        thetas.append(data[f"arr_{i}"])
        i += 1
    print(f"Pesos cargados: {len(thetas)} capas.")
    return thetas

def predecir_manual(x, thetas):
    a = np.insert(x, 0, 1)
    for i, t in enumerate(thetas):
        z = t.dot(a)
        a = sigmoid(z)
        if i < len(thetas) - 1:
            a = np.insert(a, 0, 1)
    return np.argmax(a), np.max(a)
