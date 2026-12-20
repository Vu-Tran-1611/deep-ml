import numpy as np

def train_logreg(X: np.ndarray, y: np.ndarray, learning_rate: float, iterations: int) -> tuple[list[float], ...]:
    """
    Gradient-descent training algorithm for logistic regression, optimizing parameters with Binary Cross Entropy loss.
    """
    ones = np.ones((X.shape[0],1))
    X = np.concatenate([ones,X],axis = -1)
    m_samples,n_features = X.shape 
    # X: (m,n) 

    y = y.reshape(-1,1)
    # y: (m,1)

    W = np.zeros((n_features,1))
    # W: (n,1) 

    losses = []
    for _ in range(iterations): 
        y_logit = X @ W 
        # (m,1) <= (m,n) @ (n,1)  
        
        y_pred = 1/(1 + np.exp(-y_logit))

        loss = np.sum(-y*np.log(y_pred) - (1-y) * np.log(1-y_pred))
        losses.append(np.round(loss,4)) 

        grad_w = X.T @ (y_pred - y)  
        # grad_w:  (n,1) <= (n,m) @ (m,1) 

        W = W - learning_rate * grad_w 
    
    return (W.flatten(), losses)







