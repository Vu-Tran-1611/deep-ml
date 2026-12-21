import numpy as np

def smooth_labels(y_true, num_classes, epsilon):
    """
    Create smoothed one-hot target vectors.

    Args:
        y_true: Iterable[int] of shape (N,) with values in [0, K-1]
        num_classes: int, total number of classes (K)
        epsilon: float in [0, 1]

    Returns:
        np.ndarray of shape (N, K) with smoothed probabilities.
    """
    m_samples = y_true.shape[0]
    k = num_classes
    y_smooth = np.full((m_samples,k),epsilon/k) 
    y_smooth[np.arange(m_samples),y_true] +=  1 - epsilon 
    return y_smooth 

def label_smoothing_cross_entropy(logits, y_true, num_classes, epsilon=0.1, round_decimals=None):
    """
    Compute mean cross-entropy between logits and smoothed targets using stable log-softmax.

    Args:
        logits: Array-like of shape (N, K), model output scores.
        y_true: Array-like of shape (N,), integer class indices.
        num_classes: int, number of classes (K).
        epsilon: float in [0, 1].
        round_decimals: int | None, round the loss to this many decimals if given.

    Returns:
        float: Mean cross-entropy loss.
    """
    y_true = smooth_labels(y_true,num_classes,epsilon) 

    logits = logits - np.max(logits,keepdims=True,axis=-1) 
    log_softmax= logits - np.log(np.sum(np.exp(logits),axis=-1,keepdims=True))
    loss = -np.mean( np.sum(y_true * log_softmax,axis=-1) ) 

   
    return loss

