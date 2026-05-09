import numpy as np
from .decision_tree import DecisionTree

# Random Forest - ensemble of decision trees trained on bootstrap samples,
# combined by majority vote. Each tree also picks splits from a random
# feature subset (handled inside DecisionTree.best_split), which decorrelates the trees.
class RandomForest:

    def __init__(self, n_trees=10, max_depth=10, n_features_split=10, sample_ratio=1.0, seed=42):
        self.n_trees          = n_trees
        self.max_depth        = max_depth
        self.n_features_split = n_features_split
        self.sample_ratio     = sample_ratio
        self.seed             = seed
        self.trees            = []

    def fit(self, X, y):
        rng        = np.random.RandomState(self.seed)
        n_samples  = X.shape[0]
        bag_size   = int(n_samples * self.sample_ratio)
        self.trees = []

        # Each tree is trained on a bootstrap sample (sampling with replacement).
        for t in range(self.n_trees):
            idx  = rng.choice(n_samples, size=bag_size, replace=True)
            tree = DecisionTree(max_depth=self.max_depth, n_features_split=self.n_features_split)
            tree.fit(X[idx], y[idx])
            self.trees.append(tree)

    # Majority vote: take the most-frequent prediction across all trees.
    def predict(self, X):
        all_preds = np.array([tree.predict(X) for tree in self.trees])
        n_test    = X.shape[0]
        result    = np.zeros(n_test, dtype=int)

        for i in range(n_test):
            result[i] = np.bincount(all_preds[:, i]).argmax()

        return result
