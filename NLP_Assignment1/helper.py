import matplotlib.pyplot as plt
import numpy as np
from model.naivebayes import NaiveBayes, features1, features2
from model.logreg import LogReg, featurize
from evaluation import accuracy, f_1
from nltk.stem import PorterStemmer
stemmer = PorterStemmer()


def train_smooth(train_data, test_data):
    # YOUR CODE HERE
    #     TODO:
    #         1) Re-train Naive Bayes while varying smoothing parameter k,
    #         then evaluate on test_data.
    #         2) Plot a graph of the accuracy and/or f-score given
    #         different values of k and save it, don't forget to include
    #         the graph for your submission.

    ######################### STUDENT SOLUTION #########################
    # choose array of interesting k values:
    k   = np.array([0.001, 0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.5, 2, 2.5, 5, 10])
    acc = np.zeros_like(k)
    f1  = np.zeros_like(k)
    model = NaiveBayes
    for i, ki in enumerate(k):
        print(f"Training naive bayes classifier for k = {ki} (iteration {i+1}/{len(k)})...")
        nb = model.train(train_data, k = ki)
        acc[i] = accuracy(nb, test_data)
        f1[i] = f_1(nb, test_data)
        print(f"For k={ki}: accuracy={acc[i]:.4g}, F_1={f1[i]:.4g}")

    # plotting commands:
    f=plt.figure(figsize=(12, 7.5))
    plt.semilogx(k, acc, marker="o", label="Accuracy", c="crimson", markersize=6, lw=3)
    plt.semilogx(k, f1, marker="o", label="F1 score (macroaveraged)", c="deepskyblue", markersize=6, lw=3)
    plt.xlabel("Smoothing parameter $k$", fontsize=20)
    plt.ylabel("Performance", fontsize=20)
    tick_params = {'labelsize': 20}
    plt.tick_params(axis='both', **tick_params)
    # plt.title("Naive Bayes Performance vs Smoothing Parameter $k$")
    plt.legend(fontsize=20)
    plt.grid(which="major", linewidth=0.8, alpha=0.6)
    plt.grid(which="minor", linewidth=0.4, alpha=1, linestyle=":")    
    f.savefig("naive_bayes_smoothing.png", dpi=300, bbox_inches='tight')
    ####################################################################



def train_feature_eng(train_data, test_data):
    # YOUR CODE HERE
    #     TODO:
    #         1) Improve on the basic bag of words model by changing
    #         the feature list of your model. Implement at least two
    #         variants using feature1 and feature2
    ########################### STUDENT SOLUTION ########################
    # train and test classifier using features1 (removing z most frequent words)
    nb1 = NaiveBayes()
    nb1.logprior, nb1.loglikelihood, nb1.V, nb1.classes = features1(train_data)
    print("Results for features1 (z most frequent words removed, k=1):")
    print(f"Accuracy: {accuracy(nb1, test_data):.4g}")
    print(f"F_1: {f_1(nb1, test_data):.4g}")

    # train and test classifier using features2 (stemmatization)
    nb2 = NaiveBayes()
    print("Training naive bayes classifier with features2 (stemmatization)...")
    nb2.logprior, nb2.loglikelihood, nb2.V, nb2.classes = features2(train_data)
    test_data_stemmatized = [([stemmer.stem(w) for w in doc], y) for doc, y in test_data]
    print("Results for features2 (stemmatization, k=1):")
    print(f"Accuracy: {accuracy(nb2, test_data_stemmatized):.4g}")
    print(f"F_1: {f_1(nb2, test_data_stemmatized):.4g}")
    return
    #####################################################################



def train_logreg(train_data, test_data):
    # YOUR CODE HERE
    #     TODO:
    #         1) First, assign each word in the training set a unique integer index
    #         with `buildw2i()` function (in model/logreg.py, not here)
    #         2) Now that we have `buildw2i`, we want to convert the data into
    #         matrix where the element of the matrix is 1 if the corresponding
    #         word appears in a document, 0 otherwise with `featurize()` function.
    #         3) Train Logistic Regression model with the feature matrix for 10
    #         iterations with default learning rate eta and L2 regularization
    #         with parameter C=0.1.
    #         4) Evaluate the model on the test set.
    ########################### STUDENT SOLUTION ########################
    # initialize and train the model:
    X, Y = featurize(train_data)
    model = LogReg()
    model.train(X, Y)
    classes = sorted(set(label for _, label in train_data))
    class_dict = {i_c : c for i_c, c in enumerate(classes)}

    # testing the model:
    print("Now testing...")
    X_test, _ = featurize(test_data, train_data=train_data)
    predictions = model.predict(X_test) # list with len N, contains class index
    # predicted class as string for each document i
    y_hat_lst = [class_dict[predictions[i]] for i in range(len(predictions))]

    # Look at the predicted probabilities for each test document:
    # y_hat = model.p(X_test) # (N x #classes)
    # for i, (doc, y) in enumerate(test_data):
    #     if (y_hat[i][0] < 0.6) and (y_hat[i][0] > 0.4):
    #         print(f"Doc: {doc}, y_hat(o): {y_hat[i][0]:.3g}, y_hat(no): {y_hat[i][1]:.3g}, lab_pred:{predictions[i]}, lab_true:{y}")
    
    # ==== accuracy ================
    right_pred = sum(1 for i, (_, y) in enumerate(test_data) if y_hat_lst[i] == y)
    all_pred = len(test_data)
    accuracy = right_pred / all_pred
    print("Accuracy: ", accuracy)

    ##################### F1 calculation ########################

    ########## F_1 with respect to predominant class #####
    # identify the predominant class in the test data:
    predominant_class = max(classes, key=lambda c: sum(1 for _, y in test_data if y == c))
    tp = fp = fn = 0
    for i, (_, y) in enumerate(test_data):
        y_pred = y_hat_lst[i]
        if y_pred == y == predominant_class:
            tp += 1
        elif y_pred != y and y_pred == predominant_class:
            fp += 1
        elif y_pred != y and y == predominant_class:
            fn += 1
    precision = tp / (tp + fp) 
    recall = tp / (tp + fn) 
    F_1_predominant = (2*precision*recall) / (precision + recall) 
    print("Predominant class: ", predominant_class)
    print("F_1_predominant: ", F_1_predominant)

    ########## F_1_microaveraged #########################
    F_1_lst = []
    tp = fp = fn = 0
    # calculate tp, fp, fn across all classes:
    for c in classes: 
        for i, (_, y) in enumerate(test_data):
            y_pred = y_hat_lst[i]
            if y_pred == y == c:
                tp += 1
            elif y_pred != y and y_pred == c:
                fp += 1
            elif y_pred != y and y == c:
                fn += 1
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    F_1_microaveraged = (2*precision*recall) / (precision + recall)
    print("F_1_microaveraged: ", F_1_microaveraged)

    ########## F_1_macroaveraged #########################
    F_1_lst = []
    # compute F1 for class c:
    for c in classes: 
        tp = fp = fn = 0
        for i, (_, y) in enumerate(test_data):
            y_pred = y_hat_lst[i]
            if y_pred == y == c:
                tp += 1
            elif y_pred != y and y_pred == c:
                fp += 1
            elif y_pred != y and y == c:
                fn += 1
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        F_1 = (2*precision*recall) / (precision + recall)
        F_1_lst.append(F_1)
    # average F1 over all classes:
    F_1_macroaveraged = sum(F_1_lst) / len(F_1_lst)
    print("F_1_macroaveraged: ", F_1_macroaveraged)
    return





