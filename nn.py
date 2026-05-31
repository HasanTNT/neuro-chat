import numpy as np

class NeuralNetwork:
    def __init__(self, layers):
        """layers = [input_size, hidden1, ..., output_size]"""
        self.weights = [np.random.randn(layers[i], layers[i+1]) for i in range(len(layers)-1)]
        self.biases  = [np.zeros((1, layers[i+1])) for i in range(len(layers)-1)]

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def sigmoid_deriv(self, x):
        s = self.sigmoid(x)
        return s * (1 - s)

    def forward(self, X):
        self.zs, self.activations = [], [X]
        a = X
        for W, b in zip(self.weights, self.biases):
            z = a @ W + b
            a = self.sigmoid(z)
            self.zs.append(z)
            self.activations.append(a)
        return a

    def backward(self, X, y, lr=0.1):
        m = X.shape[0]
        delta = (self.activations[-1] - y) * self.sigmoid_deriv(self.zs[-1])
        for i in reversed(range(len(self.weights))):
            dW = self.activations[i].T @ delta / m
            db = delta.mean(axis=0, keepdims=True)
            if i > 0:
                delta = (delta @ self.weights[i].T) * self.sigmoid_deriv(self.zs[i-1])
            self.weights[i] -= lr * dW
            self.biases[i]  -= lr * db

    def train(self, X, y, epochs=10000, lr=0.1):
        for epoch in range(epochs):
            self.forward(X)
            self.backward(X, y, lr)
            if epoch % 1000 == 0:
                loss = np.mean((self.activations[-1] - y) ** 2)
                print(f"Epoch {epoch:5d} | Loss: {loss:.6f}")

    def predict(self, X):
        return self.forward(X)


# --- XOR test ---
if __name__ == "__main__":
    X = np.array([[0,0],[0,1],[1,0],[1,1]])
    y = np.array([[0],[1],[1],[0]])

    nn = NeuralNetwork([2, 4, 1])
    nn.train(X, y, epochs=10000, lr=1.0)

    print("\nПредсказания XOR:")
    preds = nn.predict(X)
    for xi, yi, pi in zip(X, y, preds):
        print(f"  {xi} -> ожидалось {yi[0]}, получено {pi[0]:.4f}")
