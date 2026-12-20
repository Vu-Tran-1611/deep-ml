import numpy as np

def train_softmaxreg(X: np.ndarray, y: np.ndarray, learning_rate: float, iterations: int) -> tuple[list[float], ...]:
    """
    Gradient-descent training algorithm for Softmax regression, optimizing parameters with Cross Entropy loss.
    """

    ones = np.ones((X.shape[0],1)) 
    X = np.concatenate([ones,X],axis=-1) 
    # X: (m_samples,n_features) 

    m_samples,n_features = X.shape 

    c_classes = np.max(y) + 1  
    identity = np.eye(c_classes) 
    y = identity[y] 
    # y: (m_samples,c_classes)  


    W = np.zeros((c_classes,n_features))  
    # W: (c_classes,n_features)  

    losses = []
    for _ in range(iterations): 
        y_logit = X @ W.T 
        # y_logit: (m,c) <= (m,n) @ (n,c) 

        y_pred = np.exp(y_logit) / (np.sum(np.exp(y_logit),keepdims=True,axis=-1)) 

        loss = -np.sum(y * np.log(y_pred) )
        losses.append(np.round(loss,4)) 

        grad_w = X.T @ (y_pred - y)
        # grad_w: (n,c) <= (n,m) @ (m,c)         

        W = W - learning_rate * grad_w.T 

    
    return W,losses



