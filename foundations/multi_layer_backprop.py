import numpy as np
from typing import List


class Solution:
    def forward_and_backward(self,
                              x: List[float],
                              W1: List[List[float]], b1: List[float],
                              W2: List[List[float]], b2: List[float],
                              y_true: List[float]) -> dict:
        # Architecture: x -> Linear(W1, b1) -> ReLU -> Linear(W2, b2) -> predictions
        # Loss: MSE = mean((predictions - y_true)^2)
        #
        # Return dict with keys:
        #   'loss':  float (MSE loss, rounded to 4 decimals)
        #   'dW1':   2D list (gradient w.r.t. W1, rounded to 4 decimals)
        #   'db1':   1D list (gradient w.r.t. b1, rounded to 4 decimals)
        #   'dW2':   2D list (gradient w.r.t. W2, rounded to 4 decimals)
        #   'db2':   1D list (gradient w.r.t. b2, rounded to 4 decimals)

        # convert to np arrays for @ / T opperators 
        x, W1, b1 = np.array(x), np.array(W1), np.array(b1)
        W2, b2, y_true = np.array(W2), np.array(b2), np.array(y_true)

        # Forward Pass
        #pre-activation 
        z1 = W1 @ x +b1
        ReLU_Activation = np.maximum(0, z1)
        z2 = W2 @ ReLU_Activation + b2
        y_hat = z2

        # Backward Output Layer
        error = y_hat - y_true
        delta2 = 2 * error / len(y_true) # / len y because loss is an avg
        w2_gradient = np.outer(delta2, ReLU_Activation) # delta2 * ReLU_Activation doesnt work cus it gives flat list not a grid
        b2_gradient = delta2

        # Backward Hidden Layer
        blame = W2.T @ delta2 # delta * W2 doesnt work here because it doesnt add up the blame for each hidden neuron, .T means tanspose which flips cols and rows. @ opperator only works along rows. 
        delta1 = blame * (z1 > 0) # True = 1 in numpy / pytorch 
        w1_gradient = np.outer(delta1, x)
        b1_gradient = delta1

        loss = np.mean(error ** 2) # MSE error,square,mean

        return {
                 'loss': np.round(loss, 4),
                 'dW1': np.round(w1_gradient, 4).tolist(),
                 'db1': np.round(b1_gradient, 4).tolist(),
                 'dW2': np.round(w2_gradient, 4).tolist(),
                 'db2': np.round(b2_gradient, 4).tolist(),
                }
        