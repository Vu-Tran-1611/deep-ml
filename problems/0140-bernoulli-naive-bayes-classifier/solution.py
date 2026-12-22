import numpy as np

class NaiveBayes():
    def __init__(self, smoothing=1.0):
        self.smoothing = smoothing 
 

    def forward(self, X, y): 
        X = np.array(X) 
        y = np.array(y)
        self.num_classes = len(np.unique(y))
        self.priors = {}
        self.feature_prob = {} 
        m_samples,n_features = X.shape 

        for i in range(self.num_classes): 
            samples = X[y==i]
            self.priors[i] = len(samples) / m_samples
            self.feature_prob[i] = ( np.sum(samples,axis = 0) + self.smoothing)/ (len(samples) + self.num_classes * self.smoothing) 
        
        return self.num_classes,self.priors,self.feature_prob


    def predict(self, X):
        output = []
 
        for x in X: 
            class_results = []
            for i in range(self.num_classes): 
                log_prior = np.log(self.priors[i]) 
                log_likelihood = np.sum(
                    x * np.log(self.feature_prob[i]) + (1-x) * np.log(1-self.feature_prob[i])
                )
                log_posterior = log_prior + log_likelihood 
                class_results.append(log_posterior) 
            
            output.append(np.argmax(class_results))  
        
        return np.array(output)
