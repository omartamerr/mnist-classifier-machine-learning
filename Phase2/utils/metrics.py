import numpy as np

# Multi-class evaluation metrics implemented from scratch.

# Returns the n_classes x n_classes table where cm[i, j] = number of samples of true class i predicted as class j.
def confusion_matrix(y_true, y_pred, n_classes=10):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm

def accuracy(y_true, y_pred):
    return float(np.mean(y_true == y_pred))

# For each class compute precision = TP / (TP + FP), recall = TP / (TP + FN), and F1.
def per_class_precision_recall_f1(cm):
    n_classes = cm.shape[0]
    precision = np.zeros(n_classes)
    recall    = np.zeros(n_classes)
    f1        = np.zeros(n_classes)

    for c in range(n_classes):
        TP = cm[c, c]
        FP = cm[:, c].sum() - TP
        FN = cm[c, :].sum() - TP

        precision[c] = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        recall[c]    = TP / (TP + FN) if (TP + FN) > 0 else 0.0

        if precision[c] + recall[c] > 0:
            f1[c] = 2 * precision[c] * recall[c] / (precision[c] + recall[c])
        else:
            f1[c] = 0.0

    return precision, recall, f1

# Bundle accuracy, macro-averaged precision/recall/F1, and the confusion matrix.
def compute_all_metrics(y_true, y_pred, n_classes=10):
    cm        = confusion_matrix(y_true, y_pred, n_classes)
    p, r, f1  = per_class_precision_recall_f1(cm)

    return {
        'accuracy'       : accuracy(y_true, y_pred),
        'precision_macro': float(np.mean(p)),
        'recall_macro'   : float(np.mean(r)),
        'f1_macro'       : float(np.mean(f1)),
        'precision_per'  : p,
        'recall_per'     : r,
        'f1_per'         : f1,
        'cm'             : cm,
    }
