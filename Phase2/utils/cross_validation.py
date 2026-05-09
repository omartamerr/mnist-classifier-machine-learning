import numpy as np

# Manual K-fold cross-validation utilities.

# Shuffle the sample indices and split them into k roughly equal folds.
def kfold_indices(n_samples, k=5, seed=42):
    rng     = np.random.RandomState(seed)
    indices = np.arange(n_samples)
    rng.shuffle(indices)
    folds   = np.array_split(indices, k)
    return folds

# For each fold: train on the other k-1 folds, score on the held-out fold.
# model_fn is a callable that returns a fresh model each call.
def cross_val_score(model_fn, X, y, k=5, seed=42):
    folds  = kfold_indices(len(y), k=k, seed=seed)
    scores = []

    for i in range(k):
        val_idx   = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(k) if j != i])

        X_tr, y_tr = X[train_idx], y[train_idx]
        X_va, y_va = X[val_idx],   y[val_idx]

        model = model_fn()
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_va)

        scores.append(np.mean(y_pred == y_va))

    return float(np.mean(scores)), float(np.std(scores))
