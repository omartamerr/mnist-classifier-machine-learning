import numpy as np
import pickle
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split

from utils import (
    load_mnist, subsample_balanced,
    get_flat_features, get_pca_features
)
from models import LogisticRegression

# Lightweight script that re-trains only the deployment model (~30 sec) and
# overwrites saved_model.pkl. Useful when you don't need the full main.py pipeline.

RANDOM_SEED = 42
N_PER_CLASS = 1500

np.random.seed(RANDOM_SEED)

print("=" * 60)
print("  Training deployment model (Softmax Regression + L2)")
print("=" * 60)

print("\n[1] Loading MNIST...")
X_full, y_full = load_mnist()

print(f"\n[2] Balanced subsample: {N_PER_CLASS} per class...")
X, y = subsample_balanced(X_full, y_full, N_PER_CLASS, seed=RANDOM_SEED)

print("\n[3] Normalizing and splitting...")
X = X / 255.0
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15,
                                                    random_state=RANDOM_SEED, stratify=y)

print("\n[4] Fitting scaler and PCA on training data...")
X_train_flat, _, X_test_flat, scaler = get_flat_features(X_train, X_train, X_test)
X_train_pca, _, X_test_pca, pca     = get_pca_features(X_train_flat, X_train_flat, X_test_flat)

print("\n[5] Training Softmax Regression (L2, lambda=1e-3, 400 epochs)...")
model = LogisticRegression(learning_rate=0.5, epochs=400, lam=1e-3, penalty='l2')
model.fit(X_train_pca, y_train)

test_acc = float(np.mean(model.predict(X_test_pca) == y_test))
print(f"    Test accuracy: {test_acc:.4f}")

print("\n[6] Saving artifacts to saved_model.pkl...")
with open('saved_model.pkl', 'wb') as f:
    pickle.dump({'model': model, 'scaler': scaler, 'pca': pca}, f)
print("    Done.")

print("\n" + "=" * 60)
print("  Run 'python deploy.py' to launch the drawing GUI")
print("=" * 60)
