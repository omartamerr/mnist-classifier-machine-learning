import numpy as np

# Linear Support Vector Machine using hinge-loss SGD.
# Multi-class is handled with One-vs-Rest: one binary SVM per class.
class LinearSVM:

    def __init__(self, learning_rate=0.001, C=1.0, epochs=100):
        self.learning_rate = learning_rate
        self.C             = C
        self.epochs        = epochs
        self.classes       = None
        self.W             = None
        self.b             = None

    # Train one binary SVM with labels in {-1, +1} using subgradient SGD on the hinge loss.
    def train_binary(self, X, y_svm):
        n_samples, n_features = X.shape
        w   = np.zeros(n_features)
        b   = 0.0
        lam = 1 / self.epochs

        for epoch in range(self.epochs):
            for i in range(n_samples):
                margin = y_svm[i] * (np.dot(X[i], w) + b)

                if margin >= 1:
                    w -= self.learning_rate * (2 * lam * w)
                else:
                    w -= self.learning_rate * (2 * lam * w - self.C * y_svm[i] * X[i])
                    b -= self.learning_rate * (-self.C * y_svm[i])

        return w, b

    # Train one binary classifier per class (current class +1, others -1).
    def fit(self, X, y):
        self.classes          = np.unique(y)
        n_classes             = len(self.classes)
        n_features            = X.shape[1]

        self.W = np.zeros((n_classes, n_features))
        self.b = np.zeros(n_classes)

        for idx, c in enumerate(self.classes):
            y_binary       = np.where(y == c, 1, -1)
            w, bias        = self.train_binary(X, y_binary)
            self.W[idx]    = w
            self.b[idx]    = bias

    # Predict the class with the highest decision score across the K binary classifiers.
    def predict(self, X):
        scores = X @ self.W.T + self.b
        return self.classes[np.argmax(scores, axis=1)]
