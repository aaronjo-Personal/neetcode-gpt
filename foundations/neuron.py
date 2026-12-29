import numpy as np
from numpy.typing import NDArray


class Solution:
    def forward(self, x: NDArray[np.float64], w: NDArray[np.float64], b: float, activation: str) -> float:
        # x: 1D input array
        # w: 1D weight array (same length as x)
        # b: scalar bias
        # activation: "sigmoid" or "relu"
        #
        # Pre-activation: z = dot(x, w) + b
        # Sigmoid: σ(z) = 1 / (1 + exp(-z))
        # ReLU: max(0, z)
        # return round(your_answer, 5)
        weigted_sum = x @ w
        pre_activation = weigted_sum + b
        match activation:
            case "sigmoid":
                answer = 1 / (1 + np.exp((-1 * pre_activation)))
            case "relu":
                answer = np.maximum(0, pre_activation)
        return np.round(answer, 5)