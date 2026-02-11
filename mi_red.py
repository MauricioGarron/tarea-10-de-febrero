import numpy as np

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def sigmoid_grad(z):
    g = sigmoid(z)
    return g * (1 - g)

class MiRedNCapas:
    def __init__(self, capas, lambda_reg=0.0):
        self.capas = capas
        self.num_capas = len(capas)
        self.lambda_reg = lambda_reg
        self.Thetas = []

        # Inicialización de pesos
        for i in range(self.num_capas - 1):
            filas = capas[i+1]
            cols = capas[i] + 1
            theta = np.random.uniform(-0.06, 0.06, (filas, cols))
            self.Thetas.append(theta)

    def entrenar(self, X, y, epochs, alpha):
        m = X.shape[0]
        num_labels = self.capas[-1]

        y_matrix = np.eye(num_labels)[y]

        for ep in range(epochs):

            # FORWARD
            A = [np.c_[np.ones((m,1)), X]]
            Z = []

            for t in self.Thetas:
                z = A[-1].dot(t.T)
                Z.append(z)
                a = sigmoid(z)
                A.append(np.c_[np.ones((m,1)), a])

            # BACKPROP
            D = [None] * len(self.Thetas)
            D[-1] = A[-1][:,1:] - y_matrix

            for i in range(len(self.Thetas)-2, -1, -1):
                d_next = D[i+1]
                theta_next = self.Thetas[i+1][:,1:]
                D[i] = d_next.dot(theta_next) * sigmoid_grad(Z[i])

            # ACTUALIZAR
            for i in range(len(self.Thetas)):
                grad = D[i].T.dot(A[i]) / m
                theta_reg = self.Thetas[i].copy()
                theta_reg[:,0] = 0
                grad += (self.lambda_reg/m) * theta_reg

                self.Thetas[i] -= alpha * grad

            if ep % 500 == 0:
                print(f"Epoch {ep}")

        return self.Thetas
