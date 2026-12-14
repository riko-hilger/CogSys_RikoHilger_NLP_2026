import numpy as np

# DEFAULT:
# learning rate: 0.01
# number of iterations: 30
# L2 regularization strength: 0.1

class LogReg:
    def __init__(self, eta=0.01, num_iter=10): 
        self.eta = eta
        self.num_iter = num_iter 

    def softmax(self, inputs):
        """
        Calculate the softmax for the give inputs (array)
        :param inputs:
        :return:
        """
        # TODO: adapt for your solution
        # prevent numerical overflow by subtracting the max from inputs before exponentiating:
        exp_inputs = np.exp(inputs - np.max(inputs, axis=1, keepdims=True))
        return exp_inputs / np.sum(exp_inputs, axis=1, keepdims=True)

    def train(self, X, Y):
        #################### STUDENT SOLUTION ###################
        # weights initialization:
        self.weights = np.zeros((X.shape[1], Y.shape[1])) # (F + 1) x C matrix
        alpha = 0.1  # L2 regularization strength
        print(f"Now training with eta={self.eta}, num_iter={self.num_iter}, alpha={alpha}...")

        for i in range(self.num_iter):
            # YOUR CODE HERE
            #     TODO:
            #         1) Fill in iterative updating of weights
            N = X.shape[0]
            minibatch_size = 100  
            idx = np.random.permutation(N) # shuffle once per epoch

            for start in range(0, N, minibatch_size): 
            # iterate over the minibatches between 0 and N
                minibatch = idx[start:start + minibatch_size]   # indices for the current minibatch
                X_batch = X[minibatch, :]                       # relevant X rows for the current minibatch
                Y_batch = Y[minibatch, :]                       # relevant Y rows for the current minibatch
                m = len(minibatch)                              # length of the current minibatch
                Y_hat_batch = self.p(X_batch)   # m x C
                reg = alpha * self.weights          # L2 regularization term
                reg[-1, :] = 0                      # biases are not regularized

                # compute the gradient for the current minibatch with L2 regularization:
                # (F+1) x C   =      (m x (F + 1))^T  @   (m x C)                
                gradient      = (1/m)    * X_batch.T  @ (Y_hat_batch - Y_batch) + reg      
                self.weights -= self.eta * gradient
        return 
        #########################################################


    def p(self, X):
        # YOUR CODE HERE
        #     TODO:
        #         1) Fill in (log) probability prediction
        ################## STUDENT SOLUTION ########################
        Y_hat = self.softmax(X @ self.weights) #(N x (F + 1)) @ ((F + 1) x C) = (N x C)
        return Y_hat
        ############################################################


    def predict(self, X):
        # YOUR CODE HERE
        #     TODO:
        #         1) Replace next line with prediction of best class
        ####################### STUDENT SOLUTION ####################
        Y_hat = self.p(X) # (N x C)
        C = Y_hat.shape[1]
        N = X.shape[0]
        predictions = np.empty(N) # list with len N, contains indices of predicted class

        # iterate over predictions for each doc:
        for i in range(N):
            prob_max = 0
            for i_c in range(C):
                if Y_hat[i, i_c] > prob_max:
                    predictions[i] = i_c        # new predicted class index for this document
                    prob_max = Y_hat[i, i_c]    # update max probability for this document
        return predictions
        #############################################################


def buildw2i(vocab):
    """
    Create indexes for 'featurize()' function.

    Args:
        vocab: vocabulary constructed from the training set.

    Returns:
        Dictionaries with word as the key and index as its value.
    """
    #################### STUDENT SOLUTION ######################
    w2i_dict = {word: idx for idx, word in enumerate(vocab)}
    return w2i_dict
    ############################################################


def featurize(data, train_data=None):
    """
    Convert data into X and Y where X is the input and
    Y is the label.

    Args:
        data: Training or test data.
        train_data: Reference data to build vocabulary from.

    Returns:
        Matrix X and Y.
    """
    ##################### STUDENT SOLUTION #######################
    if train_data is None:
    # for the training step, one can call the function as featurize(train_data)
    # using it with test data always requires featurize(test_data, train_data)
        train_data = data
    classes = sorted(set(label for _, label in train_data)) # get classes in reliable order
    V = set(w for doc, _ in train_data for w in doc)        # get vocabulary 
    w2i_dict = buildw2i(V) # assign indices to vocabulary words
    N = len(data)       # number of documents
    F = len(w2i_dict)   # number of features (vocabulary size)
    C = len(classes)    # number of classes

    # Build matrices X and Y:
    X = np.zeros((N, F + 1))   # N x (F + 1) matrix, 1 additional columns for bias 
    X[:, -1] = 1               # set the bias column to 1
    Y = np.zeros((N, C)) # N x C matrix

    # Fill in the X and Y matrices with information from the data:
    class_dict = {c: i_c for i_c, c in enumerate(classes)}
    for i, (doc, label) in enumerate(data):
        for c in classes:
            if label == c:
                Y[i, class_dict[c]] = 1
                # all other c columns remain 0
        for w in doc:
            if w in w2i_dict:
            # unknown words are ignored, only known words are set to 1
                X[i, w2i_dict[w]] = 1
    return X, Y
    ##############################################################

