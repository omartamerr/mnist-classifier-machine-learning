import numpy as np

class KNN:

    def __init__(self, k=5):
        self.k       = k
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def predict(self, X):
        predictions = []

        for sample in X:
            distances  = np.sqrt(np.sum((self.X_train - sample) ** 2, axis=1))
            k_indices  = np.argsort(distances)[:self.k]
            k_labels   = self.y_train[k_indices]
            counts     = np.bincount(k_labels)
            prediction = np.argmax(counts)
            predictions.append(prediction)

        return np.array(predictions)
