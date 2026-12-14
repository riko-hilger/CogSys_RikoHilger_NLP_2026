from model.ffnn import compute_loss
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 18})


def batch_train(X, Y, model, train_flag=False):
    ################################# STUDENT SOLUTION #############################
    # YOUR CODE HERE
    #     TODO:
    #         1) Use your neural network to predict the intent
    #         (without any training) and calculate the accuracy 
    #         of the classifier. Should you be expecting high
    #         numbers yet?
    #         2) if train_flag is true, run the training for 1000 epochs using 
    #         learning rate = 0.005 and use this neural network to predict the 
    #         intent and calculate the accuracy of the classifier
    #         3) Then, plot the cost function for each iteration and
    #         compare the results after training with results before training

    # ===== 1) predict the intent without any training ================================
    print("Predicting before training...")
    M = X.shape[1]
    predictions = model.predict(X)              # list with len M, predicted class indices
    true_label_indices = np.argmax(Y, axis=0)   # get true class indices

    def accuracy(predictions, true_label_indices):
        # counting correct prefictions (tp and tn):
        right_pred = sum(1 for pred_c_index, true_c_index in zip(predictions, true_label_indices) if pred_c_index == true_c_index)
        all_pred = M
        # accuracy:
        return right_pred / all_pred
    print(f"Accuracy before training: {accuracy(predictions, true_label_indices):.4g}")

    # ====== 2) train and predict ===================================================
    if train_flag:
        method_name = "batch_GD"
        epoch_number = 1000           # 1000 epochs
        lr     = 0.005                # learning rate
        epochs = np.arange(1, epoch_number + 1)   
        # collecting loss and accuracy per epoch:
        loss_per_epoch     = []
        accuracy_per_epoch = []
        print(f"Now training the FFNN with {epoch_number} epochs, lr={lr} ...")

        for i in epochs:
            print(f"Epoch {i}") if i % 100 == 0 else None
            Y_hat = model.forward(X)
            predictions = np.argmax(Y_hat, axis=0) # list with len M, contains indices of predicted class
            loss = compute_loss(Y_hat, Y)
            loss_per_epoch.append(loss)
            accuracy_per_epoch.append(accuracy(predictions, true_label_indices))

            # backpropagation:
            dL_dW1, dL_db1, dL_dW2, dL_db2 = model.backward(X, Y)
            model.W1 -= lr/M * dL_dW1
            model.b1 -= lr/M * dL_db1
            model.W2 -= lr/M * dL_dW2
            model.b2 -= lr/M * dL_db2
            
        # ===== 3) plot =================================================
        print("Plotting results...")
        f = plt.figure(figsize=(12,7.5))
        plt.plot(epochs, accuracy_per_epoch, c="deepskyblue", label="accuracy")
        plt.xlabel("Epochs")
        plt.ylabel("accuracy")
        plt.legend(title=f"{epoch_number} epochs, $\\eta$ = {lr}")
        plt.grid()
        f.savefig(f"plots/accuracy_{method_name}_{epoch_number}_{lr}.png", dpi=120, bbox_inches='tight')

        g = plt.figure(figsize=(12,7.5))
        plt.plot(epochs, loss_per_epoch, c="crimson", label="cross-entropy loss")
        plt.xlabel("Epochs")
        plt.ylabel("cross-entropy loss")
        plt.legend(title=f"{epoch_number} epochs, $\\eta$ = {lr}")
        plt.grid()
        g.savefig(f"plots/loss_{method_name}_{epoch_number}_{lr}.png", dpi=120, bbox_inches='tight')

    ###############################################################################


def minibatch_train(X, Y, model, train_flag=False):
    ########################## STUDENT SOLUTION #############################
    # YOUR CODE HERE
    #     TODO:
    #         1) As bonus, train your neural network with batch size = 64
    #         and SGD (batch size = 1) for 1000 epochs using learning rate
    #         = 0.005. Then, plot the cost vs iteration for both cases.

    print("Now training the FFNN with mini-batches ...")
    # ===== 1) predict the intent without any training ================================
    print("Predicting before training...")
    M = X.shape[1]
    predictions = model.predict(X)              # list with len M, predicted class indices
    true_label_indices = np.argmax(Y, axis=0)   # get true class indices

    def accuracy(predictions, true_label_indices):
        # counting correct prefictions (tp and tn):
        right_pred = sum(1 for pred_c_index, true_c_index in zip(predictions, true_label_indices) if pred_c_index == true_c_index)
        all_pred = len(predictions)
        # accuracy:
        return right_pred / all_pred
    print(f"Accuracy before training: {accuracy(predictions, true_label_indices):.4g}")

    # ====== 2) train and predict ===================================================
    if train_flag:
        # store initial params so they can be used as the starting point for SGD:
        init_params = (model.W1.copy(), model.b1.copy(), model.W2.copy(), model.b2.copy())

        #############################################################################
        # ====== 2.1) train and predict with mini-batches =====================
        method_name = "mini_batch_GD"
        batch_size = 64
        epoch_number = 1000           # 1000 epochs
        lr     = 0.005                # learning rate
        epochs = np.arange(1, epoch_number + 1)   
        # collecting loss and accuracy per epoch:
        loss_per_epoch     = []
        accuracy_per_epoch = []
        print(f"Now training the FFNN with {method_name}, batch size {batch_size}, {epoch_number} epochs, lr={lr} ...")

        for i in epochs:
            print(f"Epoch {i}") if i % 100 == 0 else None
            idx = np.random.permutation(M)          # shuffle once per epoch

            # evaluate on the full dataset once per epoch:
            Y_hat = model.forward(X)
            predictions = np.argmax(Y_hat, axis=0) # list with len M, contains indices of predicted class
            loss = compute_loss(Y_hat, Y)
            loss_per_epoch.append(loss)
            accuracy_per_epoch.append(accuracy(predictions, true_label_indices))

            for start in range(0, M, batch_size): 
            # iterate over the minibatches between 0 and M
                minibatch = idx[start:start + batch_size]       # indices for the current minibatch
                X_batch = X[:, minibatch]                       # relevant X columns for the current minibatch
                Y_batch = Y[:, minibatch]                       # relevant Y columns for the current minibatch
                m = len(minibatch)                              # length of the current minibatch

                # backpropagation:
                dL_dW1, dL_db1, dL_dW2, dL_db2 = model.backward(X_batch, Y_batch)
                model.W1 -= lr/m * dL_dW1
                model.b1 -= lr/m * dL_db1
                model.W2 -= lr/m * dL_dW2
                model.b2 -= lr/m * dL_db2

        # ===== plot =================================================
        print("Plotting results...")
        f = plt.figure(figsize=(12,7.5))
        plt.plot(epochs, accuracy_per_epoch, c="deepskyblue", label="accuracy")
        plt.xlabel("Epochs")
        plt.ylabel("accuracy")
        plt.legend(title=f"{epoch_number} epochs, batch size {batch_size}, \n$\\eta$ = {lr}")
        plt.grid()
        f.savefig(f"plots/accuracy_{method_name}_{batch_size}_{epoch_number}_{lr}.png", dpi=120, bbox_inches='tight')

        g = plt.figure(figsize=(12,7.5))
        plt.plot(epochs, loss_per_epoch, c="crimson", label="cross-entropy loss")
        plt.xlabel("Epochs")
        plt.ylabel("cross-entropy loss")
        plt.legend(title=f"{epoch_number} epochs, batch size {batch_size}, \n$\\eta$ = {lr}")
        plt.grid()
        g.savefig(f"plots/loss_{method_name}_{batch_size}_{epoch_number}_{lr}.png", dpi=120, bbox_inches='tight')
        ##########################################################################################

        # reset model params:
        model.W1, model.b1, model.W2, model.b2 = init_params
        # ====== 2.1) train and predict with mini-batches =====================
        method_name = "SGD"
        batch_size = 1
        epoch_number = 1000           # 1000 epochs
        lr     = 0.005                # learning rate
        epochs = np.arange(1, epoch_number + 1)   
        # collecting loss and accuracy per epoch:
        loss_per_epoch     = []
        accuracy_per_epoch = []
        print(f"Now training the FFNN with {method_name} (batch size {batch_size}), {epoch_number} epochs, lr={lr} ...")

        for i in epochs:
            print(f"Epoch {i}") if i % 100 == 0 else None
            idx = np.random.permutation(M)          # shuffle once per epoch

            # evaluate on the full dataset once per epoch:
            Y_hat = model.forward(X)
            predictions = np.argmax(Y_hat, axis=0) # list with len M, contains indices of predicted class
            loss = compute_loss(Y_hat, Y)
            loss_per_epoch.append(loss)
            accuracy_per_epoch.append(accuracy(predictions, true_label_indices))

            for start in range(0, M, batch_size): 
            # iterate over the minibatches between 0 and M
                minibatch = idx[start:start + batch_size]       # indices for the current minibatch
                X_batch = X[:, minibatch]                       # relevant X columns for the current minibatch
                Y_batch = Y[:, minibatch]                       # relevant Y columns for the current minibatch
                m = len(minibatch)                              # length of the current minibatch

                # backpropagation:
                dL_dW1, dL_db1, dL_dW2, dL_db2 = model.backward(X_batch, Y_batch)
                model.W1 -= lr/m * dL_dW1
                model.b1 -= lr/m * dL_db1
                model.W2 -= lr/m * dL_dW2
                model.b2 -= lr/m * dL_db2

        # ===== plot =================================================
        print("Plotting results...")
        f = plt.figure(figsize=(12,7.5))
        plt.plot(epochs, accuracy_per_epoch, c="deepskyblue", label="accuracy")
        plt.xlabel("epochs")
        plt.ylabel("accuracy")
        plt.legend(title=f"{epoch_number} epochs, batch size {batch_size}, \n$\\eta$ = {lr}")
        plt.grid()
        f.savefig(f"plots/accuracy_{method_name}_{batch_size}_{epoch_number}_{lr}.png", dpi=120, bbox_inches='tight')

        g = plt.figure(figsize=(12,7.5))
        plt.plot(epochs, loss_per_epoch, c="crimson", label="cross-entropy loss")
        plt.xlabel("epochs")
        plt.ylabel("cross-entropy loss")
        plt.legend(title=f"{epoch_number} epochs, batch size {batch_size}, \n$\\eta$ = {lr}")
        plt.grid()
        g.savefig(f"plots/loss_{method_name}_{batch_size}_{epoch_number}_{lr}.png", dpi=120, bbox_inches='tight')
        ##########################################################################################

    #########################################################################
