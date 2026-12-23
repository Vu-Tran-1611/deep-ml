import numpy as np
def fit(X,y):  
    
    m_samples,n_features = X.shape 
    classes = np.unique(y)
    mean = {} 
    priors = {} 
    var = {} 

    for c in classes: 
        samples = X[ y == c ] 
        priors[c] = len(samples)/m_samples 
        mean[c] = np.mean(samples,axis=0) 
        var[c] = np.var(samples,axis=0) 

    return classes,priors,mean,var

def gaussian_naive_bayes(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    classes,priors,mean,var = fit(X_train,y_train)  
    output = []
    for x in X_test:  
        class_result = [] 
        for c in classes: 
            log_prior = np.log(priors[c]) 
            log_likelihood = np.sum(
                np.log(1/(np.sqrt(2 * np.pi * var[c]))) - ((x-mean[c])**2)/(2 * var[c]) 
            ) 
            log_posterior = log_prior + log_likelihood 
            class_result.append(log_posterior) 
        output.append(classes[np.argmax(class_result)]) 
    
    return np.array(output) 

    