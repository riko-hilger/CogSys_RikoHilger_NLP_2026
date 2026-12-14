import numpy as np
import numpy.typing as npt

from model.model_utils import softmax, relu, relu_prime
from typing import Tuple


class NeuralNetwork(object):
    def __init__(
        self, 
        input_size: int,
        hidden_size: int, 
        num_classes: int,
        seed: int = 1
    ):
        """
        Initialize neural network's weights and biases.
        """
        ############################# STUDENT SOLUTION ####################
        # YOUR CODE HERE
        #     TODO:
        #         1) Set a seed so that your model is reproducible
        #         2) Initialize weight matrices and biases with uniform
        #         distribution in the range (-1, 1).
        rng = np.random.default_rng(seed=seed)
        self.W1 = rng.uniform(-1.0, 1.0, size=(hidden_size, input_size))
        self.W2 = rng.uniform(-1.0, 1.0, size=(num_classes, hidden_size))
        self.b1 = rng.uniform(-1.0, 1.0, size=(hidden_size))
        self.b2 = rng.uniform(-1.0, 1.0, size=(num_classes))
        ###################################################################

    def forward(self, X: npt.ArrayLike) -> npt.ArrayLike:
        """
        Forward pass with X as input matrix, returning the model prediction
        Y_hat.
        """
        ######################### STUDENT SOLUTION #########################
        # YOUR CODE HERE
        #     TODO:
        #         1) Perform only a forward pass with X as input.
        K = self.W2.shape[0]
        M = X.shape[1]
        Y_hat = np.zeros((K, M)) # K x M matrix
        #            (hidden_size x V) @ (V x M) + (hidden_size x M) 
        a1    = relu( self.W1          @  X      +  self.b1[:, np.newaxis])  
        #                   (num_classes x hidden_size) @ (hidden_size x M) + (num_classes x M)  
        Y_hat = softmax(     self.W2                    @  a1               +  self.b2[:, np.newaxis])   
        return Y_hat  # K x M matrix
        #####################################################################

    def predict(self, X: npt.ArrayLike) -> npt.ArrayLike:
        """
        Create a prediction matrix with `self.forward()`
        """
        ######################### STUDENT SOLUTION ###########################
        # YOUR CODE HERE
        #     TODO:
        #         1) Create a prediction matrix of the intent data using
        #         `self.forward()` function. The shape of prediction matrix
        #         should be similar to label matrix produced with
        #         `labels_matrix()`
        Y_hat = self.forward(X)     # K x M matrix
        K = Y_hat.shape[0]
        M = Y_hat.shape[1]
        predictions = np.argmax(Y_hat, axis=0) # list with len M, contains indices of predicted class
        return predictions
        ######################################################################

    def backward(
        self, 
        X: npt.ArrayLike, 
        Y: npt.ArrayLike
    ) -> Tuple[npt.ArrayLike, npt.ArrayLike, npt.ArrayLike, npt.ArrayLike]:
        """
        Backpropagation algorithm.
        """
        ########################## STUDENT SOLUTION ###########################
        # YOUR CODE HERE
        #     TODO:
        #         1) Perform forward pass, then backpropagation
        #         to get gradient for weight matrices and biases
        #         2) Return the gradient for weight matrices and biases
        Y_hat = self.forward(X)
        z1 = self.W1 @ X + self.b1[:, np.newaxis]
        delta_2 = Y_hat - Y                             # K x M matrix
        delta_1 = self.W2.T @ delta_2 * relu_prime(z1)  # hiddden_size x M matrix 

        # Gradients for W2 and b2
        dL_dW2 = delta_2 @ relu(z1).T       # K x hidden_size matrix
        dL_db2 = np.sum(delta_2, axis=1)    # K x 1 matrix (sum over M documents)

        # Gradients for W1 and b1
        dL_dW1 = delta_1 @ X.T              # hidden_size x input_size matrix
        dL_db1 = np.sum(delta_1, axis=1)    # hidden_size x 1 matrix (sum over M documents)

        return dL_dW1, dL_db1, dL_dW2, dL_db2
        #######################################################################


def compute_loss(pred: npt.ArrayLike, truth: npt.ArrayLike) -> float:
    """
    Compute the cross entropy loss.
    """
    ########################## STUDENT SOLUTION ###########################
    # YOUR CODE HERE
    #     TODO:
    #         1) Compute the cross entropy loss between your model prediction
    #         and the ground truth.
    M = pred.shape[1]
    # Average CE loss over M documents
    true_label_indices = np.argmax(truth, axis=0)
    y_hat = np.array([pred[true_label_indices[i], i] for i in range(M)])
    L_CE = -np.sum(np.log(y_hat + 1e-12)) / M
    return L_CE
    #######################################################################