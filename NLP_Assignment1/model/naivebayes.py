import numpy as np
from nltk.stem import PorterStemmer
stemmer = PorterStemmer()

class NaiveBayes(object):

    ######################### STUDENT SOLUTION #########################
    def __init__(self):
        """Initialises a new classifier."""
        self.logprior = None        # list with len(classes)
        self.loglikelihood = None   # dict with key: (word, class), value: log P(word | class)
        self.V = None               # set of vocabulary of training data 
        self.classes = None         # set of classes in training data
    ####################################################################


    def predict(self, x):
        """Predicts the class for a document.

        Args:
            x: A document, represented as a list of words.

        Returns:
            The predicted class, represented as a string.
        """
        ################## STUDENT SOLUTION ########################
        P_NB = {} # dict with key: class, value: Naive Bayes probability P_NB(class | x)
        for c in self.classes:
            P_NB[c] = self.logprior[c]
            for w in x:          
                if (w, c) in self.loglikelihood.keys(): 
                # this condition ignores unknown words not seen in training data
                    P_NB[c] += self.loglikelihood[(w, c)]
        c_NB_max = max(P_NB, key=P_NB.get) 
        return c_NB_max # string of most probable class
        ############################################################


    @classmethod
    def train(cls, data, k=1):
        """Train a new classifier on training data using maximum
        likelihood estimation and additive smoothing.

        Args:
            cls: The Python class representing the classifier.
            data: Training data.
            k: The smoothing constant.

        Returns:
            A trained classifier, an instance of `cls`.
        """
        ##################### STUDENT SOLUTION #####################
        classes = set(y for _, y in data) # set of classes

        # ===== Calculating logprior probabilities =====
        N_doc = len(data) # number of documents
        N = {}            # number of documents from D in class c
        for c in classes:
            count=0
            for doc, label in data:
                if label == c:
                    count += 1
            N[c] = count
        logprior = {c: np.log(N[c] / N_doc) for c in classes}

        # vocabulary of all tokens/words in the training data:
        V = set(w for doc, _ in data for w in doc) 
        bigdoc = {c: [] for c in classes} # key: class, value: documents labeled with that class
        for doc, label in data:
            bigdoc[label].extend(doc)

        # ===== Calculating loglikelihood probabilities =====            
        count_w_in_class = {} # key: (word, class), value: count of word appearing in documents of class
        loglikelihood = {} # key: (word, class), value: log P(word | class)
        for c in classes:
            for w in V:
                count_w_in_class[(w, c)] = bigdoc[c].count(w)
        for c in classes:
            denominator = sum(k + count_w_in_class[(w, c)] for w in V)
            for w in V:
                loglikelihood[(w, c)] = np.log((count_w_in_class[(w, c)] + k) / denominator)
        
        # Instantiate the model and assign the learned parameters as instance attributes.
        model = cls()
        model.logprior = logprior
        model.loglikelihood = loglikelihood
        model.V = V
        model.classes = classes
        return model
        ############################################################


def features1(data, k=1):
    """
    Your feature of choice for Naive Bayes classifier.

    Args:
        data: Training data.
        k: The smoothing constant.

    Returns:
        Parameters for Naive Bayes classifier, which can
        then be used to initialize `NaiveBayes()` class
    """
    ###################### STUDENT SOLUTION ##########################
    # removing the z most frequent words
    z = 100
    print(f"Training naive bayes classifier with features1 ({z} most frequent words removed)...")
    classes = set(y for _, y in data) # set of classes

    # ===== Calculating logprior probabilities =====
    N_doc = len(data) # number of documents
    N = {}            # number of documents from D in class c
    for c in classes:
        count=0
        for doc, y in data:
            if y == c:
                count += 1
        N[c] = count
    logprior = {c: np.log(N[c] / N_doc) for c in classes}

    # vocabulary of all tokens/words in the training data:
    V = set(w for doc, _ in data for w in doc) 
    bigdoc = {c: [] for c in classes} # key: class, value: documents labeled with that class
    for doc, label in data:
        bigdoc[label].extend(doc)

    # get word frequency:
    frequency_dict = {}
    for w in V:
        frequency_dict[w] = sum(doc.count(w) for doc, _ in data)
    # exlude the z most frequent words from the vocabulary:
    most_frequent_words_dict = sorted(frequency_dict.items(), key=lambda item: item[1], reverse=True)[:z]
    for freq_w, _ in most_frequent_words_dict:
        V.discard(freq_w)
        
    # ===== Calculating loglikelihood probabilities =====            
    count_w_in_class = {} # key: (word, class), value: count of word appearing in documents of class
    loglikelihood = {} # key: (word, class), value: log P(word | class)
    for c in classes:
        for w in V:
            count_w_in_class[(w, c)] = bigdoc[c].count(w)
    for c in classes:
        denominator = sum(k + count_w_in_class[(w, c)] for w in V)
        for w in V:
            loglikelihood[(w, c)] = np.log((count_w_in_class[(w, c)] + k) / denominator)
    return logprior, loglikelihood, V, classes
    ##################################################################


def features2(data, k=1):
    """
    Your feature of choice for Naive Bayes classifier.

    Args:
        data: Training data.
        k: The smoothing constant.

    Returns:
        Parameters for Naive Bayes classifier, which can
        then be used to initialize `NaiveBayes()` class
    """
    ###################### STUDENT SOLUTION ##########################
    classes = set(y for _, y in data) # set of classes

    # ===== Calculating logprior probabilities =====
    N_doc = len(data) # number of documents
    N = {}            # number of documents from D in class c
    for c in classes:
        count=0
        for doc, y in data:
            if y == c:
                count += 1
        N[c] = count
    logprior = {c: np.log(N[c] / N_doc) for c in classes}

    # stemmatized vocabulary of all tokens/words in the training data:
    V_stemmatized = set(stemmer.stem(w) for doc, _ in data for w in doc) 
    bigdoc = {c: [] for c in classes} # key: class, value: documents labeled with that class
    for doc, label in data:
        bigdoc[label].extend([stemmer.stem(w) for w in doc])

    # ===== Calculating loglikelihood probabilities =====            
    count_w_in_class = {} # key: (word, class), value: count of word appearing in documents of class
    loglikelihood = {} # key: (word, class), value: log P(word | class)
    for c in classes:
        for w in V_stemmatized:
            count_w_in_class[(w, c)] = bigdoc[c].count(w)
    for c in classes:
        denominator = sum(k + count_w_in_class[(w, c)] for w in V_stemmatized)
        for w in V_stemmatized:
            loglikelihood[(w, c)] = np.log((count_w_in_class[(w, c)] + k) / denominator)

    return logprior, loglikelihood, V_stemmatized, classes
    ##################################################################

