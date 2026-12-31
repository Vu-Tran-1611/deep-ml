import numpy as np
 

def layer_normalize(X,eps,gamma,beta):  
    # X: (batch_size,seq_len,d_model)
    mean = np.mean(X,keepdims=True,axis=-1) 
    var = np.var(X,keepdims=True,axis=-1) 

    normalized_X = (X - mean) / np.sqrt(var + eps)
    
    return gamma * normalized_X + beta 

def transformer_encoder_layer(X: np.ndarray, weights: dict, num_heads: int, eps: float = 1e-5) -> np.ndarray:
    """
    Forward pass of a single Transformer Encoder Layer.

    Args:
        X: Input tensor of shape (batch_size, seq_len, d_model)
        weights: Dictionary containing all weight matrices and normalization parameters
        num_heads: Number of attention heads
        eps: Epsilon for layer normalization

    Returns:
        Output tensor of shape (batch_size, seq_len, d_model)
    """
    # Your code here
    W_q,W_k,W_v,W_o= weights["W_q"], weights["W_k"],weights["W_v"],weights["W_o"] 
    # W: (d,d)
    W1,b1 = weights["W1"],weights["b1"]
    W2,b2 = weights["W2"],weights["b2"] 
    gamma1,beta1 = weights["gamma1"],weights["beta1"]
    gamma2,beta2 = weights["gamma2"],weights["beta2"]  


    batch_size,seq_len,d_model = X.shape  
    # X: (b,s,d)
    head_dim = d_model // num_heads 

    Q = X @ W_q  
    K = X @ W_k
    V = X @ W_v
    # Q,K,V: (b,s,d) <= (b,s,d) @ (d,d)  

    Q = Q.reshape(batch_size,seq_len,num_heads,head_dim).transpose(0,2,1,3)
    K = K.reshape(batch_size,seq_len,num_heads,head_dim).transpose(0,2,1,3)
    V = V.reshape(batch_size,seq_len,num_heads,head_dim).transpose(0,2,1,3)
    # Q,K,V: (batch,num_heads,seq,head_dim)

    attention_logit = (Q @ K.transpose(0,1,3,2)) / np.sqrt(head_dim) 
    # attention_logit: (b,n,s,s) <= (batch,num_heads,seq,head_dim) @ (batch,num_heads,head_dim,seq)
    attention_logit = attention_logit - np.max(attention_logit,keepdims=True,axis=-1)
    attention_score = np.exp(attention_logit) / np.sum(np.exp(attention_logit),keepdims=True,axis=-1)

    contextual_vector = attention_score @ V 
    # (b,num_heads,seq,head_dim) <= (b,n,s,s) @ (b,num_heads,seq,head_dim)
    contextual_vector = contextual_vector.transpose(0,2,1,3).reshape(batch_size,seq_len,d_model)
    # contextual_vector: (batch_size,seq_len,d_model)
    contextual_vector = contextual_vector @ W_o 

    normalized_vector = layer_normalize(X + contextual_vector,eps,gamma1,beta1) 
    expanded_vector = normalized_vector @ W1 + b1  
    expanded_vector = np.maximum(expanded_vector,0) 
    compressed_vector = expanded_vector @ W2 + b2 
    compressed_vector = layer_normalize(normalized_vector + compressed_vector,eps,gamma2,beta2) 

    return compressed_vector
    
