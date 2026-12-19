import numpy as np
def linear_regression_normal_equation(X: list[list[float]], y: list[float]) -> list[float]: 
    X = np.array(X) 
    y = np.array(y)
    m_samples,n_features = X.shape 

    # X: (m_samples,n_features) 
    # y: (1,m_samples) 
    # X @ W = y 
    # X.T @ X @ W = X.T @ y 
    # W = (X.T @ X)^-1 @ X.T @ y 

    W = np.linalg.inv(X.T @ X) @ X.T @ y 
    theta = np.round(W,4)
    return theta