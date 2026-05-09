import numpy as np

# Multinomial (softmax) logistic regression with optional L1 / L2 regularization.
# Trained with batch gradient descent on the cross-entropy loss.
class LogisticRegression:

    def __init__(self, learning_rate=0.1, epochs=300, lam=0.0, penalty=None):
        self.learning_rate = learning_rate
        self.epochs        = epochs
        self.lam           = lam
        self.penalty       = penalty
        self.W             = None
        self.b             = None
        self.classes       = None

    # Numerically stable softmax: subtract row max before exp to avoid overflow.
    def softmax(self, z):
        z     = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    # One-hot encode integer labels into a (N, K) matrix.
    def one_hot(self, y, n_classes):
        Y = np.zeros((len(y), n_classes))
        Y[np.arange(len(y)), y] = 1
        return Y

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.classes          = np.unique(y)
        n_classes             = len(self.classes)

        self.W = np.zeros((n_features, n_classes))
        self.b = np.zeros(n_classes)
        Y      = self.one_hot(y, n_classes)

        # Gradient descent: dW = (1/N) X^T (P - Y) plus regularization gradient.
        for epoch in range(self.epochs):
            z = X @ self.W + self.b
            P = self.softmax(z)

            dW = (1 / n_samples) * X.T @ (P - Y)
            db = (1 / n_samples) * np.sum(P - Y, axis=0)

            if self.penalty == 'l2':
                dW += 2 * self.lam * self.W
            elif self.penalty == 'l1':
                dW += self.lam * np.sign(self.W)

            self.W -= self.learning_rate * dW
            self.b -= self.learning_rate * db

    # Predict the class with the highest softmax probability.
    def predict(self, X):
        z = X @ self.W + self.b
        P = self.softmax(z)
        return self.classes[np.argmax(P, axis=1)]
