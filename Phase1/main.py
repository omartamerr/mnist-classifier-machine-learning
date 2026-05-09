import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.metrics import ConfusionMatrixDisplay

from utils import (
    load_mnist, filter_two_classes,
    get_flat_features, get_pca_features, get_hog_features,
    compute_all_metrics
)
from models import LogisticRegression, KNN, NaiveBayes, DecisionTree, LinearSVM

CLASS_A       = 0
CLASS_B       = 1
RANDOM_SEED   = 42
KNN_DT_SUBSET = 3000

print("=" * 60)
print("  CSE382 - Phase 1: Binary Image Classification")
print(f"  Task: Digit {CLASS_A}  vs  Digit {CLASS_B}")
print("  Models implemented from scratch using NumPy")
print("=" * 60)

print("\n[1] Loading MNIST dataset...")
X_all, y_all = load_mnist()
print(f"    Full dataset: {X_all.shape[0]} samples, {X_all.shape[1]} features")

print(f"\n[2] Selecting Digit {CLASS_A} and Digit {CLASS_B}...")
X, y = filter_two_classes(X_all, y_all, CLASS_A, CLASS_B)
print(f"    Total: {len(y)}  |  Class 0: {np.sum(y==0)}  |  Class 1: {np.sum(y==1)}")
ratio = np.sum(y == 0) / np.sum(y == 1)
print("    Classes are balanced." if 0.8 <= ratio <= 1.2 else f"    Class imbalance ratio={ratio:.2f}")

print("\n[3] Normalizing pixel values to [0, 1]...")
X = X / 255.0

print("\n[4] Splitting dataset (70% / 15% / 15%)...")
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=RANDOM_SEED, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.1765, random_state=RANDOM_SEED, stratify=y_temp)
print(f"    Train: {len(y_train)}  |  Val: {len(y_val)}  |  Test: {len(y_test)}")

print("\n[5] Extracting features...")
X_train_flat, X_val_flat, X_test_flat = get_flat_features(X_train, X_val, X_test)
print(f"    Flattening  -> {X_train_flat.shape[1]} features")
X_train_pca, X_val_pca, X_test_pca   = get_pca_features(X_train_flat, X_val_flat, X_test_flat)
print(f"    PCA         -> {X_train_pca.shape[1]} features")
X_train_hog, X_val_hog, X_test_hog   = get_hog_features(X_train, X_val, X_test)
print(f"    HOG         -> {X_train_hog.shape[1]} features")

print("\n[6] Training models...")
print("-" * 60)

def run_model(model, X_tr, y_tr, X_te, y_te, name):
    print(f"  Training {name}...")
    model.fit(X_tr, y_tr)
    y_pred  = model.predict(X_te)
    metrics = compute_all_metrics(y_te, y_pred)
    metrics['name']   = name
    metrics['y_pred'] = y_pred
    print(f"    Accuracy: {metrics['accuracy']:.4f}   F1: {metrics['f1']:.4f}\n")
    return metrics

results = []
results.append(run_model(LogisticRegression(learning_rate=0.1, epochs=500),
                         X_train_pca, y_train, X_test_pca, y_test, "Logistic Regression"))
results.append(run_model(KNN(k=5),
                         X_train_pca[:KNN_DT_SUBSET], y_train[:KNN_DT_SUBSET],
                         X_test_pca, y_test, "KNN (k=5)"))
results.append(run_model(NaiveBayes(),
                         X_train_pca, y_train, X_test_pca, y_test, "Naive Bayes"))
results.append(run_model(DecisionTree(max_depth=10),
                         X_train_pca[:KNN_DT_SUBSET], y_train[:KNN_DT_SUBSET],
                         X_test_pca, y_test, "Decision Tree"))
results.append(run_model(LinearSVM(learning_rate=0.001, C=1.0, epochs=200),
                         X_train_pca, y_train, X_test_pca, y_test, "Linear SVM"))

print("=" * 68)
print("  RESULTS SUMMARY")
print("=" * 68)
print(f"  {'Model':<22} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>9}")
print("  " + "-" * 62)
for r in results:
    print(f"  {r['name']:<22} {r['accuracy']:>9.4f} {r['precision']:>10.4f} {r['recall']:>8.4f} {r['f1']:>9.4f}")
print("=" * 68)

print("\n[7] Feature comparison (Logistic Regression)...")
feat_results = []
for fname, (X_tr, X_te) in {
    'Flattening (784)': (X_train_flat, X_test_flat),
    'PCA (50)'        : (X_train_pca,  X_test_pca),
    'HOG (128)'       : (X_train_hog,  X_test_hog),
}.items():
    m = LogisticRegression(learning_rate=0.1, epochs=300)
    m.fit(X_tr, y_train)
    y_pred = m.predict(X_te)
    met    = compute_all_metrics(y_test, y_pred)
    met['name'] = fname
    feat_results.append(met)
    print(f"  {fname:<20}  Accuracy: {met['accuracy']:.4f}   F1: {met['f1']:.4f}")

print("\n[8] Saving plots...")

fig, axes = plt.subplots(1, len(results), figsize=(22, 4))
fig.suptitle(f'Confusion Matrices - Digit {CLASS_A} vs Digit {CLASS_B}', fontsize=13, fontweight='bold')
for ax, r in zip(axes, results):
    ConfusionMatrixDisplay(r['cm'], display_labels=[f'Digit {CLASS_A}', f'Digit {CLASS_B}']).plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(r['name'], fontsize=10)
plt.tight_layout()
plt.savefig('confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.close()

x = np.arange(len(results)); w = 0.35
fig, ax = plt.subplots(figsize=(11, 5))
b1 = ax.bar(x-w/2, [r['accuracy'] for r in results], w, label='Accuracy', color='steelblue')
b2 = ax.bar(x+w/2, [r['f1']       for r in results], w, label='F1-Score',  color='coral')
ax.set_xticks(x); ax.set_xticklabels([r['name'] for r in results], rotation=15, ha='right')
ax.set_ylim(0.85, 1.01); ax.legend(); ax.grid(axis='y', linestyle='--', alpha=0.5)
ax.set_title(f'Model Comparison - Digit {CLASS_A} vs Digit {CLASS_B}', fontweight='bold')
for bar in list(b1)+list(b2):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002, f'{bar.get_height():.4f}', ha='center', va='bottom', fontsize=8)
plt.tight_layout(); plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight'); plt.close()

x2 = np.arange(len(feat_results))
fig, ax = plt.subplots(figsize=(7, 4))
b1 = ax.bar(x2-w/2, [r['accuracy'] for r in feat_results], w, label='Accuracy', color='mediumseagreen')
b2 = ax.bar(x2+w/2, [r['f1']       for r in feat_results], w, label='F1-Score',  color='orchid')
ax.set_xticks(x2); ax.set_xticklabels([r['name'] for r in feat_results])
ax.set_ylim(0.85, 1.01); ax.legend(); ax.grid(axis='y', linestyle='--', alpha=0.5)
ax.set_title('Feature Extraction Comparison', fontweight='bold')
for bar in list(b1)+list(b2):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002, f'{bar.get_height():.4f}', ha='center', va='bottom', fontsize=9)
plt.tight_layout(); plt.savefig('feature_comparison.png', dpi=150, bbox_inches='tight'); plt.close()

fig, axes = plt.subplots(2, 5, figsize=(12, 5))
fig.suptitle(f'Sample Images - Digit {CLASS_A} (top) vs Digit {CLASS_B} (bottom)', fontweight='bold')
c0 = np.where(y==0)[0]; c1 = np.where(y==1)[0]
for i in range(5):
    axes[0,i].imshow(X[c0[i]].reshape(28,28), cmap='gray'); axes[0,i].axis('off'); axes[0,i].set_title(f'Digit {CLASS_A}')
    axes[1,i].imshow(X[c1[i]].reshape(28,28), cmap='gray'); axes[1,i].axis('off'); axes[1,i].set_title(f'Digit {CLASS_B}')
plt.tight_layout(); plt.savefig('sample_images.png', dpi=150, bbox_inches='tight'); plt.close()

print("    Saved: confusion_matrices.png")
print("    Saved: model_comparison.png")
print("    Saved: feature_comparison.png")
print("    Saved: sample_images.png")
print("\n" + "=" * 60)
print("  Phase 1 Complete!")
print("=" * 60)
