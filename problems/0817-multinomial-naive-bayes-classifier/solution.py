import numpy as np

def fit(X,y,alpha): 
    m_samples,n_features = X.shape
    prior = {} 
    feature_prob = {} 
    classes = np.unique(y) 

    for c in classes: 
        samples = X[y==c] 
        prior[c] = len(samples)/m_samples 
        feature_prob[c] = (np.sum(samples,axis=0) + alpha )/ (np.sum(samples) + n_features * alpha)
    
    return classes,prior,feature_prob

def multinomial_naive_bayes(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, alpha: float = 1.0) -> np.ndarray: 
    classes, prior,feature_prob = fit(X_train,y_train,alpha) 
    output = [] 

    for x in X_test: 
        class_result = [] 
        for c in classes: 
            log_prior = np.log(prior[c]) 
            log_likelihood = np.sum(
                x * np.log(feature_prob[c])
            ) 
            log_posterior = log_prior + log_likelihood
            class_result.append(log_posterior) 
        
        output.append(classes[np.argmax(class_result)])

    return np.array(output)   
