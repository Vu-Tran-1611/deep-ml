import numpy as np

def linear_regression_gradient_descent(X: np.ndarray, y: np.ndarray, alpha: float, iterations: int) -> np.ndarray:
    """
    Perform linear regression using gradient descent.

    Args:
        X: Feature matrix of shape (m, n) where first column is all ones (for intercept)
        y: Target vector of shape (m,)
        alpha: Learning rate
        iterations: Number of gradient descent iterations
    
    Returns:
        Learned weights as a 1D array of shape (n,)
    """
    m, n = X.shape
    y = y.reshape(-1, 1)  # Ensure y is a column vector
    theta = np.zeros((n, 1))  # Initialize weights to zeros
    
    # X: (m,n) 
    # theta: (n,1)
    # y: (m,1)
    for _ in range(iterations): 
        y_pred = X @ theta  
        # y_pred = (m,1) 
        
        grad_theta = 1/m * X.T @ (y_pred - y) 
        # grad_theta: (n,1) <= (n,m) @ (m,1)

        theta = theta - alpha * grad_theta

    return theta.flatten()