import numpy as np

class LinearSVM:

    def __init__(self, learning_rate=0.001, C=1.0, epochs=300):
        self.learning_rate = learning_rate
        self.C             = C
        self.epochs        = epochs
        self.w             = None
        self.b             = None

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0.0

        y_svm = np.where(y == 0, -1, 1)
        lam   = 1 / self.epochs

        for epoch in range(self.epochs):
            for i in range(n_samples):
                margin = y_svm[i] * (np.dot(X[i], self.w) + self.b)

                if margin >= 1:
                    self.w -= self.learning_rate * (2 * lam * self.w)
                else:
                    self.w -= self.learning_rate * (2 * lam * self.w - self.C * y_svm[i] * X[i])
                    self.b -= self.learning_rate * (-self.C * y_svm[i])

    def predict(self, X):
        scores = np.dot(X, self.w) + self.b
        return (scores >= 0).astype(int)
