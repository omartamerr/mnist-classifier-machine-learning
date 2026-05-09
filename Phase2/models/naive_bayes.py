import numpy as np

# Gaussian Naive Bayes - assumes features are conditionally independent given the
# class and follow a per-class Gaussian distribution.
class NaiveBayes:

    def __init__(self):
        self.classes = None
        self.mean    = {}
        self.var     = {}
        self.prior   = {}

    # Estimate per-class mean, variance, and prior probability.
    def fit(self, X, y):
        self.classes = np.unique(y)

        for c in self.classes:
            X_c           = X[y == c]
            self.mean[c]  = X_c.mean(axis=0)
            self.var[c]   = X_c.var(axis=0) + 1e-9
            self.prior[c] = len(X_c) / len(y)

    # Log of the Gaussian PDF (log-space avoids tiny-number underflow).
    def gaussian_log_pdf(self, x, mean, var):
        return -0.5 * np.log(2 * np.pi * var) - 0.5 * ((x - mean) ** 2) / var

    def predict(self, X):
        predictions = []

        # For each sample: pick the class with the highest log posterior =
        # log P(y) + sum over features of log P(x_i | y).
        for sample in X:
            posteriors = []

            for c in self.classes:
                log_prior      = np.log(self.prior[c])
                log_likelihood = np.sum(self.gaussian_log_pdf(sample, self.mean[c], self.var[c]))
                posteriors.append(log_prior + log_likelihood)

            predictions.append(self.classes[np.argmax(posteriors)])

        return np.array(predictions)
