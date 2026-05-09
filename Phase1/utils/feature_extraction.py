import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from skimage.feature import hog

def get_flat_features(X_train, X_val, X_test):
    scaler       = StandardScaler()
    X_train_flat = scaler.fit_transform(X_train)
    X_val_flat   = scaler.transform(X_val)
    X_test_flat  = scaler.transform(X_test)
    return X_train_flat, X_val_flat, X_test_flat

def get_pca_features(X_train_flat, X_val_flat, X_test_flat, n_components=50):
    pca         = PCA(n_components=n_components, random_state=42)
    X_train_pca = pca.fit_transform(X_train_flat)
    X_val_pca   = pca.transform(X_val_flat)
    X_test_pca  = pca.transform(X_test_flat)
    print(f"    PCA: {n_components} components explain {pca.explained_variance_ratio_.sum():.1%} of total variance")
    return X_train_pca, X_val_pca, X_test_pca

def extract_hog_features(X_data):
    features = []
    for img in X_data:
        img_2d   = img.reshape(28, 28)
        hog_feat = hog(img_2d, orientations=8, pixels_per_cell=(7, 7),
                       cells_per_block=(1, 1), visualize=False)
        features.append(hog_feat)
    return np.array(features)

def get_hog_features(X_train, X_val, X_test):
    X_train_raw = extract_hog_features(X_train)
    X_val_raw   = extract_hog_features(X_val)
    X_test_raw  = extract_hog_features(X_test)

    scaler      = StandardScaler()
    X_train_hog = scaler.fit_transform(X_train_raw)
    X_val_hog   = scaler.transform(X_val_raw)
    X_test_hog  = scaler.transform(X_test_raw)

    return X_train_hog, X_val_hog, X_test_hog
