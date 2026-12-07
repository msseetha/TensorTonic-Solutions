import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    # Write code here
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim == 1:
        X_arr.reshape(-1, 1)
    y_arr = np.asarray(y, dtype=float).reshape(-1)

    n_samples, n_features = X_arr.shape
    w = np.zeros(n_features, dtype=float)
    b = 0.0
    
    for _ in range(steps):
        logits = X_arr @ w + b
        probs = _sigmoid(logits)
        err = probs - y_arr

        grad_w = (X_arr.T @ err) / n_samples
        grad_b = float(np.mean(err))

        w -= lr * grad_w
        b -= lr * grad_b

    return w, b