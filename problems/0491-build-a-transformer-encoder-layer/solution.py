import numpy as np
def layer_norm(X,gamma,beta,eps = 1e-5):
    mean = np.mean(X,keepdims=True,axis=-1) 
    var = np.var(X,keepdims=True,axis=-1)

    normalizedX = (X-mean) / np.sqrt(var + eps) 
    return normalizedX * gamma + beta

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
    Wq,Wk,Wv,Wo = weights["W_q"],weights["W_k"],weights["W_v"],weights["W_o"] 
    W1,W2,b1,b2 = weights["W1"],weights["W2"],weights["b1"],weights["b2"] 
    gamma1,gamma2,beta1,beta2 = weights["gamma1"],weights["gamma2"],weights["beta1"],weights["beta2"]

    batch,seq,d_model = X.shape 
    head_dims = d_model // num_heads 

    Q = X @ Wq
    K = X @ Wk
    V = X @ Wv 
    # Q,K,V: (batch,seq,d_model) <= (batch,seq,d_model) @ (d_model,d_model)

    Q = Q.reshape(batch,seq,num_heads,head_dims).transpose(0,2,1,3) 
    K = K.reshape(batch,seq,num_heads,head_dims).transpose(0,2,1,3) 
    V = V.reshape(batch,seq,num_heads,head_dims).transpose(0,2,1,3) 
    # Q,K,V: (batch,num_heads,seq,head_dims

    attention_logits = (Q @ K.transpose(0,1,3,2)) / np.sqrt(head_dims)
    # attention: (b,n,s,s) <= (b,n,s,h) @ (b,n,h,s) 
    attention_logits = attention_logits - np.max(attention_logits,keepdims=True,axis=-1)
    attention_scores = np.exp(attention_logits) / np.sum(np.exp(attention_logits),keepdims=True,axis=-1)

    contextual_vector = attention_scores @ V 
    # contextual: (b,n,s,h) <= (b,n,s,s) @ (b,n,s,h)

    contextual_vector = contextual_vector.transpose(0,2,1,3).reshape(batch,seq,-1)
    # contextual_vector: (b,s,d) 
    contextual_vector = contextual_vector @ Wo 
    # contextual_vector: (b,s,d) <= (b,s,d) @ (d,d)
    contextual_vector = layer_norm(X + contextual_vector,gamma1,beta1,eps) 
    expanded_vector = contextual_vector @ W1 + b1 
    expanded_vector = np.maximum(expanded_vector,0) 
    compressed_vector = expanded_vector @ W2 + b2 
    X = layer_norm(contextual_vector + compressed_vector,gamma2,beta2,eps) 

    return X





