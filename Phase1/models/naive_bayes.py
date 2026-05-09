import numpy as np

class NaiveBayes:

    def __init__(self):
        self.classes = None
        self.mean    = {}
        self.var     = {}
        self.prior   = {}

    def fit(self, X, y):
        self.classes = np.unique(y)

        for c in self.classes:
            X_c           = X[y == c]
            self.mean[c]  = X_c.mean(axis=0)
            self.var[c]   = X_c.var(axis=0) + 1e-9
            self.prior[c] = len(X_c) / len(y)

    def gaussian_pdf(self, x, mean, var):
        coefficient = 1.0 / np.sqrt(2 * np.pi * var)
        exponent    = np.exp(-0.5 * ((x - mean) ** 2) / var)
        return coefficient * exponent

    def predict(self, X):
        predictions = []

        for sample in X:
            posteriors = []

            for c in self.classes:
                log_prior      = np.log(self.prior[c])
                log_likelihood = np.sum(np.log(self.gaussian_pdf(sample, self.mean[c], self.var[c])))
                posteriors.append(log_prior + log_likelihood)

            predictions.append(self.classes[np.argmax(posteriors)])

        return np.array(predictions)
