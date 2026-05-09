import numpy as np

# Decision Tree classifier built recursively using Gini impurity as the split criterion.
# At each node a random subset of features is searched for speed.
class DecisionTree:

    def __init__(self, max_depth=10, n_features_split=20):
        self.max_depth        = max_depth
        self.n_features_split = n_features_split
        self.tree             = None

    # Gini impurity: 1 - sum(p_i^2) over class probabilities.
    def gini(self, y):
        if len(y) == 0:
            return 0.0
        classes, counts = np.unique(y, return_counts=True)
        probs = counts / len(y)
        return 1.0 - np.sum(probs ** 2)

    # Search a random feature subset and percentile thresholds, return the
    # split that minimizes the weighted Gini of the two children.
    def best_split(self, X, y):
        best_gini   = float('inf')
        best_feat   = None
        best_thresh = None

        n_features      = X.shape[1]
        n_choose        = min(self.n_features_split, n_features)
        feature_indices = np.random.choice(n_features, size=n_choose, replace=False)

        for feat in feature_indices:
            thresholds = np.percentile(X[:, feat], np.linspace(10, 90, 10))

            for thresh in thresholds:
                left_mask  = X[:, feat] <= thresh
                right_mask = ~left_mask

                if left_mask.sum() == 0 or right_mask.sum() == 0:
                    continue

                g_left  = self.gini(y[left_mask])
                g_right = self.gini(y[right_mask])
                g_split = (left_mask.sum() * g_left + right_mask.sum() * g_right) / len(y)

                if g_split < best_gini:
                    best_gini   = g_split
                    best_feat   = feat
                    best_thresh = thresh

        return best_feat, best_thresh

    # Recursively build the tree until max depth or pure node.
    def build_tree(self, X, y, depth=0):
        if len(y) == 0:
            return 0
        if len(np.unique(y)) == 1:
            return int(y[0])
        if depth >= self.max_depth:
            return int(np.bincount(y).argmax())

        feat, thresh = self.best_split(X, y)

        if feat is None:
            return int(np.bincount(y).argmax())

        left_mask  = X[:, feat] <= thresh
        right_mask = ~left_mask

        return {
            'feature'   : feat,
            'threshold' : thresh,
            'left'      : self.build_tree(X[left_mask],  y[left_mask],  depth + 1),
            'right'     : self.build_tree(X[right_mask], y[right_mask], depth + 1),
        }

    def fit(self, X, y):
        self.tree = self.build_tree(X, y)

    # Walk the tree by comparing the sample's feature value to the threshold at each node.
    def predict_one(self, sample, node):
        if not isinstance(node, dict):
            return node
        if sample[node['feature']] <= node['threshold']:
            return self.predict_one(sample, node['left'])
        else:
            return self.predict_one(sample, node['right'])

    def predict(self, X):
        return np.array([self.predict_one(sample, self.tree) for sample in X])
