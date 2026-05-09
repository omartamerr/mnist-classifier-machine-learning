import numpy as np

def compute_confusion_values(y_true, y_pred):
    TP = int(np.sum((y_pred == 1) & (y_true == 1)))
    TN = int(np.sum((y_pred == 0) & (y_true == 0)))
    FP = int(np.sum((y_pred == 1) & (y_true == 0)))
    FN = int(np.sum((y_pred == 0) & (y_true == 1)))
    return TP, TN, FP, FN

def accuracy(y_true, y_pred):
    TP, TN, FP, FN = compute_confusion_values(y_true, y_pred)
    return (TP + TN) / len(y_true)

def precision(y_true, y_pred):
    TP, TN, FP, FN = compute_confusion_values(y_true, y_pred)
    return TP / (TP + FP) if (TP + FP) > 0 else 0.0

def recall(y_true, y_pred):
    TP, TN, FP, FN = compute_confusion_values(y_true, y_pred)
    return TP / (TP + FN) if (TP + FN) > 0 else 0.0

def f1_score(y_true, y_pred):
    p = precision(y_true, y_pred)
    r = recall(y_true, y_pred)
    return (2 * p * r) / (p + r) if (p + r) > 0 else 0.0

def confusion_matrix(y_true, y_pred):
    TP, TN, FP, FN = compute_confusion_values(y_true, y_pred)
    return np.array([[TN, FP],
                     [FN, TP]])

def compute_all_metrics(y_true, y_pred):
    return {
        'accuracy' : accuracy(y_true, y_pred),
        'precision': precision(y_true, y_pred),
        'recall'   : recall(y_true, y_pred),
        'f1'       : f1_score(y_true, y_pred),
        'cm'       : confusion_matrix(y_true, y_pred),
    }
