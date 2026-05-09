import numpy as np

class LogisticRegression:

    def __init__(self, learning_rate=0.1, epochs=500):
        self.learning_rate = learning_rate
        self.epochs        = epochs
        self.w             = None
        self.b             = None

    def sigmoid(self, z):
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0.0

        for epoch in range(self.epochs):
            z     = np.dot(X, self.w) + self.b
            y_hat = self.sigmoid(z)

            dw = (1 / n_samples) * np.dot(X.T, (y_hat - y))
            db = (1 / n_samples) * np.sum(y_hat - y)

            self.w -= self.learning_rate * dw
            self.b -= self.learning_rate * db

    def predict(self, X):
        z     = np.dot(X, self.w) + self.b
        y_hat = self.sigmoid(z)
        return (y_hat >= 0.5).astype(int)
