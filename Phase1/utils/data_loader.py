import numpy as np
import urllib.request
import gzip
import os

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

def load_images(filepath):
    with gzip.open(filepath, 'rb') as f:
        data = np.frombuffer(f.read(), np.uint8, offset=16)
    return data.reshape(-1, 784).astype(np.float32)

def load_labels(filepath):
    with gzip.open(filepath, 'rb') as f:
        data = np.frombuffer(f.read(), np.uint8, offset=8)
    return data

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

def filter_two_classes(X, y, class_a, class_b):
    mask       = (y == class_a) | (y == class_b)
    X_filtered = X[mask]
    y_filtered = (y[mask] == class_b).astype(int)
    return X_filtered, y_filtered
