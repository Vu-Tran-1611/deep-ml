import numpy as np
def train_neuron(features: np.ndarray, labels: np.ndarray, initial_weights: np.ndarray, initial_bias: float, learning_rate: float, epochs: int) -> (np.ndarray, float, list[float]):
    # Your code here 
    ones = np.ones((features.shape[0],1))
    X = np.concatenate([ones,features],axis=-1)   
    m_samples,n_features = X.shape
    # X: (m_samples,n_features) 

    y = labels.reshape(-1,1) 
    # y: (m_samples,1) 

    b = np.array([[initial_bias]])
    W = initial_weights.reshape(-1,1)   
    W = np.concatenate([b,W],axis = 0) 
    # W: (n_features,1) 

    mse_values = []
    for _ in range(epochs): 
        y_logit = X @ W  
        # (m,1) <= (m,n) @ (n,1)
        
        y_pred = 1 / (1 + np.exp(-y_logit)) 
        # (m,1) 

        loss = 1/(m_samples) * np.sum((y_pred - y)**2)
        mse_values.append(np.round(loss,4))  

        # dloss/dW = dloss/dy_pred * dy_pred/dlogit * dlogit/dW
        grad_w = 2/m_samples * X.T @ ((y_pred-y) * (y_pred) * (1-y_pred))
        # (n,1) <= (n,m) @ (m,1)

        W = W - learning_rate * grad_w 
    
    W = W.flatten()
    updated_bias = np.round(W[0],4) 
    updated_weights = np.round(W[1:],4)

    return updated_weights, updated_bias, mse_values