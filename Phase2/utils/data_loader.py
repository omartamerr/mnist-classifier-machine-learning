import numpy as np
import urllib.request
import gzip
import os

# Loads the raw MNIST IDX-format files (downloads them on first run).

MNIST_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"

FILES = {
    'train_images': 'train-images-idx3-ubyte.gz',
    'train_labels': 'train-labels-idx1-ubyte.gz',
    'test_images' : 't10k-images-idx3-ubyte.gz',
    'test_labels' : 't10k-labels-idx1-ubyte.gz',
}

def download_file(url, filepath):
    if not os.path.exists(filepath):
        print(f"    Downloading {os.path.basename(filepath)}...")
        urllib.request.urlretrieve(url, filepath)
    else:
        print(f"    Already cached: {os.path.basename(filepath)}")

# Skip the 16-byte IDX header and read pixels as a (N, 784) float array.
def load_images(filepath):
    with gzip.open(filepath, 'rb') as f:
        data = np.frombuffer(f.read(), np.uint8, offset=16)
    return data.reshape(-1, 784).astype(np.float32)

# Skip the 8-byte IDX header and read labels as integers.
def load_labels(filepath):
    with gzip.open(filepath, 'rb') as f:
        data = np.frombuffer(f.read(), np.uint8, offset=8)
    return data.astype(np.int64)

# Returns the combined (train + test) MNIST set so we can resplit it ourselves.
def load_mnist(data_dir='mnist_data'):
    os.makedirs(data_dir, exist_ok=True)

    for fname in FILES.values():
        download_file(MNIST_URL + fname, os.path.join(data_dir, fname))

    X_train = load_images(os.path.join(data_dir, FILES['train_images']))
    y_train = load_labels(os.path.join(data_dir, FILES['train_labels']))
    X_test  = load_images(os.path.join(data_dir, FILES['test_images']))
    y_test  = load_labels(os.path.join(data_dir, FILES['test_labels']))

    X = np.concatenate([X_train, X_test], axis=0)
    y = np.concatenate([y_train, y_test], axis=0)

    return X, y

# Pick exactly n_per_class samples from each class so the dataset is perfectly balanced.
def subsample_balanced(X, y, n_per_class, seed=42):
    rng     = np.random.RandomState(seed)
    classes = np.unique(y)
    indices = []

    for c in classes:
        c_idx  = np.where(y == c)[0]
        chosen = rng.choice(c_idx, size=n_per_class, replace=False)
        indices.append(chosen)

    indices = np.concatenate(indices)
    rng.shuffle(indices)
    return X[indices], y[indices]
