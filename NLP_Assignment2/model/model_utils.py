import numpy as np
import numpy.typing as npt

from typing import Tuple, List, Set


def bag_of_words_matrix(sentences: List[str]) -> npt.ArrayLike:
    """
    Convert the dataset into V x M matrix.
    """
    ############################# STUDENT SOLUTION ##########################
    # YOUR CODE HERE
    # ===== Get vocabulary and word frequencies ========================
    # Split into words and punctuation
    def tokenization(sentences) -> npt.ArrayLike:
        tokenized_sentences = []
        for number, sentence in enumerate(sentences):
            splitted_sentence = sentence.split()
            N = len(splitted_sentence)
            i = 0
            while i < N:
                word = splitted_sentence[i]
                if word.endswith("?") or word.endswith(".") or word.endswith(",") or word.endswith("!"):
                    punctuation = word[-1]
                    word = word[:-1]
                    splitted_sentence[i] = word
                    splitted_sentence.insert(i + 1, punctuation)
                    N += 1
                    i += 2
                else:
                    i += 1
            # print(number+1, splitted_sentence)
            tokenized_sentences.append(splitted_sentence)
        return tokenized_sentences

    tokenized_sentences = tokenization(sentences)
    # print(tokenized_sentences)

    # Get frequency of each word/token:
    vocab_frequency = {}
    for sentence in tokenized_sentences:
        for token in sentence:
            if token not in vocab_frequency.keys():
                vocab_frequency[token] = 0
            vocab_frequency[token] += 1

    # ======= Eliminate rare words ======================================
    number_of_rare_words = 0
    for word in vocab_frequency.keys():
        if vocab_frequency[word] < 2:
            vocab_frequency[word] = 0
            number_of_rare_words += 1

    # ====== create X matrix =============================================
    M = len(sentences)                                # number of documents (or sentences)
    V = len(vocab_frequency) - number_of_rare_words   # number of features (vocabulary size)
    X = np.zeros((V, M))                              # V x M matrix

    # ===== fill matrix X with token counts per sentence ===============================
    # only words with frequency > 1 get index:
    token_to_index = {token: i for i, token in zip(range(V), (token for token in vocab_frequency.keys() if vocab_frequency[token] > 1))}
    for i, sentence in enumerate(tokenized_sentences):
        for token in sentence:
            # ignore rare words (frequency <= 1):
            if token in token_to_index.keys(): 
                X[token_to_index[token], i] += 1

    return X
    #########################################################################


def labels_matrix(data: Tuple[List[str], Set[str]]) -> npt.ArrayLike:
    """
    Convert the dataset into K x M matrix.
    """
    ############################# STUDENT SOLUTION ##########################
    # YOUR CODE HERE
    # ===== create Y matrix ==================================
    label_to_index = {label: i for i, label in enumerate(sorted(data[1]))}
    K = len(data[1])    # number of unique labels
    M = len(data[0])    # number of documents (or sentences)
    Y = np.zeros((K, M))
    # print(f"Y has shape {K} x {M}.")

    # ===== fill matrix Y with label per sentence ==========
    for i, label in enumerate(data[0]):
        Y[label_to_index[label], i] = 1

    return Y
    #########################################################################


def softmax(z: npt.ArrayLike) -> npt.ArrayLike:
    """
    Softmax function.
    """
    ############################# STUDENT SOLUTION ##########################
    # YOUR CODE HERE
    # prevent numerical overflow by subtracting the max from inputs before exponentiating:
    exp_inputs = np.exp(z - np.max(z, axis=0, keepdims=True))
    return exp_inputs / np.sum(exp_inputs, axis=0, keepdims=True)
    #########################################################################


def relu(z: npt.ArrayLike) -> npt.ArrayLike:
    """
    Rectified Linear Unit function.
    """
    ############################# STUDENT SOLUTION ##########################
    # YOUR CODE HERE
    return np.maximum(0, z)
    #########################################################################


def relu_prime(z: npt.ArrayLike) -> npt.ArrayLike:
    """
    First derivative of ReLU function.
    """
    ############################# STUDENT SOLUTION ##########################
    # YOUR CODE HERE
    relu_derivative = z.copy()
    mask = z >= 0
    relu_derivative[mask] = 1
    relu_derivative[~mask] = 0
    return relu_derivative
    #########################################################################