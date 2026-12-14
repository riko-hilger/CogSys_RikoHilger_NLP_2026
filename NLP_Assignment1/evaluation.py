def accuracy(classifier, data):
    """Computes the accuracy of a classifier on reference data.

    Args:
        classifier: A classifier.
        data: Reference data.

    Returns:
        The accuracy of the classifier on the test data, a float.
    """
    ##################### STUDENT SOLUTION #########################
    # counting correct prefictions (tp and tn):
    right_pred = sum(1 for x, y in data if classifier.predict(x) == y)
    # counting all predictions (just the total number of documents):
    all_pred = len(data)
    # accuracy:
    acc = right_pred / all_pred
    return acc
    ################################################################

def f_1(classifier, data):
    """Computes the F_1-score of a classifier on reference data.

    Args:
        classifier: A classifier.
        data: Reference data.

    Returns:
        The F_1-score of the classifier on the test data, a float.
    """
    ##################### STUDENT SOLUTION #########################
    # Jurafsky and Martin say (p.115): '[M]icroaverage is dominated by the more frequent class 
    # (in this case spam), since the counts are pooled. The macroaverage better reflects the
    # statistics of the smaller classes, and so is more appropriate when performance on all
    # the classes is equally important.'
    # So the macroaverage seems to me the best choice for getting a good metric for different data.
    # Two other options:
    # (i)  Microaverage
    # (ii) F1 with respect to most predominant class

    classes = set([y for _, y in data])

    ########## F_1 with respect to predominant class #####
    # predominant_class = max(classes, key=lambda c: sum(1 for _, y in data if y == c))
    # tp = fp = fn = 0
    # for i, (x, y) in enumerate(data):
    #     y_pred = classifier.predict(x)
    #     if y_pred == y == predominant_class:
    #         tp += 1
    #     elif y_pred != y and y_pred == predominant_class:
    #         fp += 1
    #     elif y_pred != y and y == predominant_class:
    #         fn += 1
    # precision = tp / (tp + fp) 
    # recall = tp / (tp + fn) 
    # F_1_predominant = (2*precision*recall) / (precision + recall) 
    # return F_1_predominant

    ########## F_1_microaveraged #########################
    # F_1_lst = []
    # y_pred_lst = [classifier.predict(x) for x, _ in data]
    # tp = fp = fn = 0
    # for c in classes: 
    #     for i, (x, y) in enumerate(data):
    #         y_pred = y_pred_lst[i]
    #         if y_pred == y == c:
    #             tp += 1
    #         elif y_pred != y and y_pred == c:
    #             fp += 1
    #         elif y_pred != y and y == c:
    #             fn += 1
    # precision = tp / (tp + fp)
    # recall = tp / (tp + fn)
    # F_1_microaveraged = (2*precision*recall) / (precision + recall)
    # return F_1_microaveraged
    
    ########## F_1_macroaveraged #########################
    F_1_lst = []
    y_pred_lst = [classifier.predict(x) for x, _ in data] # list of classifier predictions for each document
    # compute F_1 for class c:
    for c in classes: 
        tp = fp = fn = 0
        for i, (x, y) in enumerate(data):
            y_pred = y_pred_lst[i]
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
    # average over F1 of all classes:
    F_1_macroaveraged = sum(F_1_lst) / len(F_1_lst)
    return F_1_macroaveraged
    ################################################################
