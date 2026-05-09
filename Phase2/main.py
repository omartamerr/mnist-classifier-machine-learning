import numpy as np
import matplotlib.pyplot as plt
import pickle
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.metrics import ConfusionMatrixDisplay

from utils import (
    load_mnist, subsample_balanced,
    get_flat_features, get_pca_features, get_hog_features,
    compute_all_metrics, cross_val_score
)
from models import LogisticRegression, KNN, NaiveBayes, DecisionTree, LinearSVM, RandomForest

# Phase 2 main pipeline: loads MNIST, trains 6 models, applies four
# improvement techniques, saves all plots and the deployment model.

RANDOM_SEED = 42      # fixes the random state so runs are reproducible
N_PER_CLASS = 1500    # samples drawn per class to keep the dataset balanced
SLOW_SUBSET = 3000    # smaller training set for slow models (KNN, DT, SVM, RF)

np.random.seed(RANDOM_SEED)

print("=" * 68)
print("  CSE382 - Phase 2: Multi-Class Image Classification (10 classes)")
print("  Models implemented from scratch using NumPy")
print("=" * 68)

# Step 1: download (or reuse cached) MNIST and load it as one big matrix.
print("\n[1] Loading MNIST dataset...")
X_full, y_full = load_mnist()
print(f"    Full dataset: {X_full.shape[0]} samples, {X_full.shape[1]} features")

# Step 2: take a balanced 1500-per-class subsample so all 10 classes are equal.
print(f"\n[2] Balanced subsample: {N_PER_CLASS} samples per class...")
X, y = subsample_balanced(X_full, y_full, N_PER_CLASS, seed=RANDOM_SEED)
print(f"    Selected: {len(y)} samples ({N_PER_CLASS} per class x 10 classes)")

# Step 3: scale pixel values from [0, 255] into [0, 1].
print("\n[3] Normalizing pixel values to [0, 1]...")
X = X / 255.0

# Step 4: stratified 70/15/15 split (test_size=0.1765 of the remainder gives 15% of the original).
print("\n[4] Splitting dataset (70% / 15% / 15%)...")
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=RANDOM_SEED, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.1765, random_state=RANDOM_SEED, stratify=y_temp)
print(f"    Train: {len(y_train)}  |  Val: {len(y_val)}  |  Test: {len(y_test)}")

# Step 5: build all three feature representations (Flattening, PCA, HOG).
print("\n[5] Extracting features...")
X_train_flat, X_val_flat, X_test_flat, flat_scaler = get_flat_features(X_train, X_val, X_test)
print(f"    Flattening  -> {X_train_flat.shape[1]} features")
X_train_pca, X_val_pca, X_test_pca, pca_obj = get_pca_features(X_train_flat, X_val_flat, X_test_flat)
print(f"    PCA         -> {X_train_pca.shape[1]} features")
X_train_hog, X_val_hog, X_test_hog = get_hog_features(X_train, X_val, X_test)
print(f"    HOG         -> {X_train_hog.shape[1]} features")

# Step 6: train and evaluate the six baseline models on PCA features.
print("\n[6] Baseline models (PCA features)...")
print("-" * 68)

# Helper: train one model, evaluate it on the test set, print the basic metrics.
def run_model(model, X_tr, y_tr, X_te, y_te, name):
    print(f"  Training {name}...")
    model.fit(X_tr, y_tr)
    y_pred  = model.predict(X_te)
    metrics = compute_all_metrics(y_te, y_pred)
    metrics['name']   = name
    metrics['y_pred'] = y_pred
    print(f"    Accuracy: {metrics['accuracy']:.4f}   F1 (macro): {metrics['f1_macro']:.4f}\n")
    return metrics

results = []
results.append(run_model(LogisticRegression(learning_rate=0.5, epochs=500),
                         X_train_pca, y_train, X_test_pca, y_test, "Softmax Regression"))
results.append(run_model(KNN(k=5),
                         X_train_pca[:SLOW_SUBSET], y_train[:SLOW_SUBSET],
                         X_test_pca, y_test, "KNN (k=5)"))
results.append(run_model(NaiveBayes(),
                         X_train_pca, y_train, X_test_pca, y_test, "Naive Bayes"))
results.append(run_model(DecisionTree(max_depth=12),
                         X_train_pca[:SLOW_SUBSET], y_train[:SLOW_SUBSET],
                         X_test_pca, y_test, "Decision Tree"))
results.append(run_model(LinearSVM(learning_rate=0.001, C=1.0, epochs=80),
                         X_train_pca[:SLOW_SUBSET], y_train[:SLOW_SUBSET],
                         X_test_pca, y_test, "Linear SVM (OvR)"))
results.append(run_model(RandomForest(n_trees=15, max_depth=12, n_features_split=10),
                         X_train_pca[:SLOW_SUBSET], y_train[:SLOW_SUBSET],
                         X_test_pca, y_test, "Random Forest"))

print("=" * 68)
print("  BASELINE RESULTS")
print("=" * 68)
print(f"  {'Model':<22} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>9}")
print("  " + "-" * 62)
for r in results:
    print(f"  {r['name']:<22} {r['accuracy']:>9.4f} {r['precision_macro']:>10.4f} {r['recall_macro']:>8.4f} {r['f1_macro']:>9.4f}")
print("=" * 68)

# Step 7: train three representative models on each of the three feature sets to
# show how feature choice interacts with model choice.
print("\n[7] Feature comparison (Flattening / PCA / HOG with three models)...")
print("-" * 68)
feature_sets = {
    'Flattening (784)': (X_train_flat, X_test_flat),
    'PCA (50)'        : (X_train_pca,  X_test_pca),
    'HOG (128)'       : (X_train_hog,  X_test_hog),
}
feat_results = {fname: {} for fname in feature_sets}

# For each feature type we train the same three models so the table is comparable.
for fname, (X_tr, X_te) in feature_sets.items():
    softmax_m = LogisticRegression(learning_rate=0.5, epochs=300, lam=1e-3, penalty='l2')
    softmax_m.fit(X_tr, y_train)
    y_pred = softmax_m.predict(X_te)
    feat_results[fname]['Softmax LR'] = compute_all_metrics(y_test, y_pred)

    knn_m = KNN(k=5)
    knn_m.fit(X_tr[:SLOW_SUBSET], y_train[:SLOW_SUBSET])
    y_pred = knn_m.predict(X_te)
    feat_results[fname]['KNN (k=5)'] = compute_all_metrics(y_test, y_pred)

    nb_m = NaiveBayes()
    nb_m.fit(X_tr, y_train)
    y_pred = nb_m.predict(X_te)
    feat_results[fname]['Naive Bayes'] = compute_all_metrics(y_test, y_pred)

    for mname, met in feat_results[fname].items():
        print(f"  {fname:<20} {mname:<14} -> Accuracy: {met['accuracy']:.4f}   F1: {met['f1_macro']:.4f}")

# Step 8 (Improvement 1): pick the best hyperparameter using 3-fold CV.
# `lambda k=k:` captures the current loop value into the lambda's default argument.
print("\n[8] Improvement 1: Hyperparameter tuning with 3-fold cross-validation...")
print("-" * 68)
cv_subset = 1500
X_cv, y_cv = X_train_pca[:cv_subset], y_train[:cv_subset]

# Sweep KNN's k - take the value that gives the highest CV accuracy.
print("  Tuning KNN k...")
k_values = [1, 3, 5, 7, 9, 11]
knn_cv   = []
for k in k_values:
    mean, std = cross_val_score(lambda k=k: KNN(k=k), X_cv, y_cv, k=3, seed=RANDOM_SEED)
    knn_cv.append((k, mean, std))
    print(f"    k = {k:2d}  -> CV accuracy = {mean:.4f}  (+/- {std:.4f})")
best_k = max(knn_cv, key=lambda r: r[1])[0]
print(f"  Best k = {best_k}")

# Same procedure for Decision Tree max_depth.
print("\n  Tuning Decision Tree max_depth...")
depths = [4, 6, 8, 10, 12, 16]
dt_cv  = []
for d in depths:
    mean, std = cross_val_score(lambda d=d: DecisionTree(max_depth=d), X_cv, y_cv, k=3, seed=RANDOM_SEED)
    dt_cv.append((d, mean, std))
    print(f"    depth = {d:2d}  -> CV accuracy = {mean:.4f}  (+/- {std:.4f})")
best_d = max(dt_cv, key=lambda r: r[1])[0]
print(f"  Best max_depth = {best_d}")

# Final test-set evaluation using the best hyperparameters from CV.
print("\n  Retraining best KNN and Decision Tree on full train set...")
tuned_results = []
tuned_results.append(run_model(KNN(k=best_k),
                               X_train_pca[:SLOW_SUBSET], y_train[:SLOW_SUBSET],
                               X_test_pca, y_test, f"KNN tuned (k={best_k})"))
tuned_results.append(run_model(DecisionTree(max_depth=best_d),
                               X_train_pca[:SLOW_SUBSET], y_train[:SLOW_SUBSET],
                               X_test_pca, y_test, f"DT tuned (depth={best_d})"))

# Step 9 (Improvement 2): sweep regularization strength to expose the bias-variance tradeoff.
# We collect train AND val accuracy at each lambda so we can plot both later.
print("[9] Improvement 2: L1 / L2 regularization sweep (Softmax Regression)...")
print("-" * 68)
lambdas      = [0.0, 1e-4, 1e-3, 1e-2, 1e-1]
reg_results  = {'none': [], 'l1': [], 'l2': []}

for lam in lambdas:
    # lambda = 0 is the unregularized baseline; only fit it once.
    if lam == 0.0:
        m = LogisticRegression(learning_rate=0.5, epochs=400)
        m.fit(X_train_pca, y_train)
        train_acc = float(np.mean(m.predict(X_train_pca) == y_train))
        val_acc   = float(np.mean(m.predict(X_val_pca)   == y_val))
        reg_results['none'].append((lam, train_acc, val_acc))
        print(f"  lambda = {lam:>7.4f}  none  ->  train = {train_acc:.4f}  val = {val_acc:.4f}")
        continue

    # For non-zero lambda, train one model per penalty type (L1 and L2).
    for penalty in ['l1', 'l2']:
        m = LogisticRegression(learning_rate=0.5, epochs=400, lam=lam, penalty=penalty)
        m.fit(X_train_pca, y_train)
        train_acc = float(np.mean(m.predict(X_train_pca) == y_train))
        val_acc   = float(np.mean(m.predict(X_val_pca)   == y_val))
        reg_results[penalty].append((lam, train_acc, val_acc))
        print(f"  lambda = {lam:>7.4f}  {penalty:<4} ->  train = {train_acc:.4f}  val = {val_acc:.4f}")

# Step 10 (Improvement 3): grow the forest and watch validation accuracy rise.
# This demonstrates variance reduction by averaging many high-variance trees.
print("\n[10] Improvement 3: Random Forest ensemble size sweep...")
print("-" * 68)
n_trees_list = [1, 3, 5, 10, 15, 25]
rf_curve     = []
for n in n_trees_list:
    rf = RandomForest(n_trees=n, max_depth=12, n_features_split=10, seed=RANDOM_SEED)
    rf.fit(X_train_pca[:SLOW_SUBSET], y_train[:SLOW_SUBSET])
    val_acc = float(np.mean(rf.predict(X_val_pca) == y_val))
    rf_curve.append((n, val_acc))
    print(f"  n_trees = {n:2d}  ->  val accuracy = {val_acc:.4f}")

# Step 11 (Improvement 4): train on increasing fractions of the data.
# A large train-vs-val gap at small N indicates over-fitting (high variance).
print("\n[11] Improvement 4: Learning curves (Softmax Regression)...")
print("-" * 68)
train_sizes = [200, 500, 1000, 2000, 4000, 7000, len(y_train)]
lc_train    = []
lc_val      = []
for n in train_sizes:
    n = min(n, len(y_train))
    m = LogisticRegression(learning_rate=0.5, epochs=300, lam=1e-3, penalty='l2')
    m.fit(X_train_pca[:n], y_train[:n])
    train_acc = float(np.mean(m.predict(X_train_pca[:n]) == y_train[:n]))
    val_acc   = float(np.mean(m.predict(X_val_pca)       == y_val))
    lc_train.append(train_acc)
    lc_val.append(val_acc)
    print(f"  size = {n:5d}  ->  train = {train_acc:.4f}  val = {val_acc:.4f}")

# Step 12: render every figure used in the report.
print("\n[12] Saving plots...")

# One sample image per class (Figure 1 in the report).
fig, axes = plt.subplots(2, 5, figsize=(12, 5))
fig.suptitle('Sample Images - 10 Digit Classes', fontweight='bold')
for c in range(10):
    idx = np.where(y == c)[0][0]
    axes[c // 5, c % 5].imshow(X[idx].reshape(28, 28), cmap='gray')
    axes[c // 5, c % 5].axis('off')
    axes[c // 5, c % 5].set_title(f'Digit {c}')
plt.tight_layout()
plt.savefig('sample_images.png', dpi=150, bbox_inches='tight')
plt.close()

# Confusion matrix for each baseline model (Figure 2).
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
fig.suptitle('Confusion Matrices (Test Set)', fontsize=13, fontweight='bold')
for ax, r in zip(axes.flat, results):
    ConfusionMatrixDisplay(r['cm'], display_labels=list(range(10))).plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(r['name'], fontsize=11)
    ax.set_xlabel('')
    ax.set_ylabel('')
plt.tight_layout()
plt.savefig('confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.close()

# Side-by-side accuracy and F1 bars for the six baseline models (Figure 3).
x = np.arange(len(results)); w = 0.35
fig, ax = plt.subplots(figsize=(12, 5))
b1 = ax.bar(x - w / 2, [r['accuracy'] for r in results], w, label='Accuracy', color='steelblue')
b2 = ax.bar(x + w / 2, [r['f1_macro'] for r in results], w, label='F1 (macro)', color='coral')
ax.set_xticks(x); ax.set_xticklabels([r['name'] for r in results], rotation=15, ha='right')
ax.set_ylim(0.0, 1.05); ax.legend(); ax.grid(axis='y', linestyle='--', alpha=0.5)
ax.set_title('Baseline Model Comparison (10 classes)', fontweight='bold')
for bar in list(b1) + list(b2):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005, f'{bar.get_height():.3f}',
            ha='center', va='bottom', fontsize=8)
plt.tight_layout(); plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight'); plt.close()

# Grouped bars: 3 feature types on the x-axis, 3 model bars per group (Figure 4).
feat_names    = list(feat_results.keys())
model_names   = ['Softmax LR', 'KNN (k=5)', 'Naive Bayes']
colors        = ['mediumseagreen', 'orchid', 'gold']
x_f           = np.arange(len(feat_names))
bar_w         = 0.25

fig, ax = plt.subplots(figsize=(11, 5))
for i, mname in enumerate(model_names):
    accs = [feat_results[fn][mname]['accuracy'] for fn in feat_names]
    bars = ax.bar(x_f + (i - 1) * bar_w, accs, bar_w, label=mname, color=colors[i])
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8)

ax.set_xticks(x_f); ax.set_xticklabels(feat_names)
ax.set_ylim(0.0, 1.05); ax.set_ylabel('Accuracy')
ax.set_title('Feature Extraction Comparison Across Models', fontweight='bold')
ax.legend(); ax.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout(); plt.savefig('feature_comparison.png', dpi=150, bbox_inches='tight'); plt.close()

# CV accuracy vs hyperparameter for KNN (left) and Decision Tree (right) (Figure 5).
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].errorbar([k for k, _, _ in knn_cv], [m for _, m, _ in knn_cv],
                 yerr=[s for _, _, s in knn_cv], marker='o', color='steelblue')
axes[0].set_title('KNN: CV accuracy vs k')
axes[0].set_xlabel('k'); axes[0].set_ylabel('CV accuracy')
axes[0].grid(linestyle='--', alpha=0.5)

axes[1].errorbar([d for d, _, _ in dt_cv], [m for _, m, _ in dt_cv],
                 yerr=[s for _, _, s in dt_cv], marker='o', color='coral')
axes[1].set_title('Decision Tree: CV accuracy vs max_depth')
axes[1].set_xlabel('max_depth'); axes[1].set_ylabel('CV accuracy')
axes[1].grid(linestyle='--', alpha=0.5)
plt.tight_layout(); plt.savefig('cv_tuning.png', dpi=150, bbox_inches='tight'); plt.close()

# Train and validation accuracy vs lambda for L1 (left) and L2 (right) (Figure 6).
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
none_lam, none_tr, none_va = reg_results['none'][0]

for penalty, color in [('l1', 'mediumseagreen'), ('l2', 'orchid')]:
    pts = reg_results[penalty]
    lams = [r[0] for r in pts]
    tr   = [r[1] for r in pts]
    va   = [r[2] for r in pts]

    if penalty == 'l1':
        ax = axes[0]
    else:
        ax = axes[1]

    ax.plot(lams, tr, 'o-', label='Train accuracy', color=color)
    ax.plot(lams, va, 's--', label='Val accuracy',  color='gray')
    ax.axhline(none_tr, linestyle=':', color='black', alpha=0.4, label='no reg (train)')
    ax.axhline(none_va, linestyle=':', color='red',   alpha=0.4, label='no reg (val)')
    ax.set_xscale('log')
    ax.set_xlabel('lambda'); ax.set_ylabel('Accuracy')
    ax.set_title(f'{penalty.upper()} Regularization')
    ax.grid(linestyle='--', alpha=0.5); ax.legend(fontsize=8)

plt.tight_layout(); plt.savefig('regularization_curve.png', dpi=150, bbox_inches='tight'); plt.close()

# Validation accuracy as the number of trees in the forest grows (Figure 7).
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot([n for n, _ in rf_curve], [v for _, v in rf_curve], 'o-', color='darkgreen')
ax.set_xlabel('Number of trees'); ax.set_ylabel('Val accuracy')
ax.set_title('Random Forest: validation accuracy vs ensemble size', fontweight='bold')
ax.grid(linestyle='--', alpha=0.5)
plt.tight_layout(); plt.savefig('random_forest_curve.png', dpi=150, bbox_inches='tight'); plt.close()

# Train and validation accuracy as the training-set size grows (Figure 8).
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(train_sizes, lc_train, 'o-', label='Train accuracy', color='steelblue')
ax.plot(train_sizes, lc_val,   's--', label='Val accuracy',   color='coral')
ax.set_xlabel('Training set size'); ax.set_ylabel('Accuracy')
ax.set_title('Learning Curves - Softmax Regression (L2)', fontweight='bold')
ax.legend(); ax.grid(linestyle='--', alpha=0.5)
plt.tight_layout(); plt.savefig('learning_curves.png', dpi=150, bbox_inches='tight'); plt.close()

print("    Saved: sample_images.png")
print("    Saved: confusion_matrices.png")
print("    Saved: model_comparison.png")
print("    Saved: feature_comparison.png")
print("    Saved: cv_tuning.png")
print("    Saved: regularization_curve.png")
print("    Saved: random_forest_curve.png")
print("    Saved: learning_curves.png")

print("\n" + "=" * 68)
print("  TUNED MODEL RESULTS")
print("=" * 68)
print(f"  {'Model':<28} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>9}")
print("  " + "-" * 64)
for r in tuned_results:
    print(f"  {r['name']:<28} {r['accuracy']:>9.4f} {r['precision_macro']:>10.4f} {r['recall_macro']:>8.4f} {r['f1_macro']:>9.4f}")
print("=" * 68)

# Step 13: train the final model with the best regularization setting and pickle it
# together with the fitted scaler and PCA so deploy.py can load them directly.
print("\n[13] Saving final model for deployment...")
final_model = LogisticRegression(learning_rate=0.5, epochs=400, lam=1e-3, penalty='l2')
final_model.fit(X_train_pca, y_train)
final_test_acc = float(np.mean(final_model.predict(X_test_pca) == y_test))
print(f"    Final softmax (L2, lambda=1e-3) test accuracy: {final_test_acc:.4f}")

with open('saved_model.pkl', 'wb') as f:
    pickle.dump({'model': final_model, 'scaler': flat_scaler, 'pca': pca_obj}, f)
print("    Saved: saved_model.pkl")

print("\n" + "=" * 68)
print("  Phase 2 Complete!")
print("=" * 68)
