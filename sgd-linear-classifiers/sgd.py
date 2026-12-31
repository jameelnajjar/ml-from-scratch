#################################
#jameelnajjar
#################################


import numpy as np
import numpy.random
from sklearn.datasets import fetch_openml
import sklearn.preprocessing
import matplotlib.pyplot as plt

"""
Please use the provided function signature for the SGD implementation.
Feel free to add functions and other code, and submit this file with the name sgd.py
"""


def helper():
    mnist = fetch_openml('mnist_784', as_frame=False)
    data = mnist['data']
    labels = mnist['target']

    neg, pos = "0", "8"
    train_idx = numpy.random.RandomState(0).permutation(np.where((labels[:60000] == neg) | (labels[:60000] == pos))[0])
    test_idx = numpy.random.RandomState(0).permutation(np.where((labels[60000:] == neg) | (labels[60000:] == pos))[0])

    train_data_unscaled = data[train_idx[:6000], :].astype(float)
    train_labels = (labels[train_idx[:6000]] == pos) * 2 - 1

    validation_data_unscaled = data[train_idx[6000:], :].astype(float)
    validation_labels = (labels[train_idx[6000:]] == pos) * 2 - 1

    test_data_unscaled = data[60000 + test_idx, :].astype(float)
    test_labels = (labels[60000 + test_idx] == pos) * 2 - 1

    # Preprocessing
    train_data = sklearn.preprocessing.scale(train_data_unscaled, axis=0, with_std=False)
    validation_data = sklearn.preprocessing.scale(validation_data_unscaled, axis=0, with_std=False)
    test_data = sklearn.preprocessing.scale(test_data_unscaled, axis=0, with_std=False)
    return train_data, train_labels, validation_data, validation_labels, test_data, test_labels



def SGD_hinge(data, labels, C, eta_0, T):
    """
    Implements SGD for hinge loss.
    """
    # 1. Initialization
    N, D = data.shape
    w = np.zeros(D)

    for t in range(1, T + 1):
        # Sample index i
        i = np.random.randint(N)
        x_i = data[i, :]
        y_i = labels[i]

        # Calculate learning rate
        eta_t = eta_0 / t

        # Calculate margin
        margin = y_i * np.dot(w, x_i)

        # Calculating the Update
        if margin < 1:
            #Update with both regularization and loss gradient
            w = (1 - eta_t) * w + eta_t * C * y_i * x_i
        else:
            # Update with only regularization gradient
            w = (1 - eta_t) * w

    return w
#################################################################
#PART_A
#################################################################
def get_classification_error(w, data, labels):

    # 1. Calculate the prediction score (w * x_i) for all samples
    # np.dot(data, w) performs (data[i] . w) for every row i in data
    scores = np.dot(data, w)

    # 2. Get the predicted class (sign of the score)
    # np.sign returns +1, 0, or -1. Using 'where' to map 0 to +1 to handle exact zero cases.
    # In a real-world scenario, a score of 0 is typically resolved arbitrarily, e.g., to +1.
    predicted_labels = np.sign(scores)

    # 3. Check where the predicted labels DO NOT match the true labels
    # The comparison returns a boolean array
    misclassified = (predicted_labels != labels)

    # 4. Count misclassified samples and divide by total samples
    error_count = np.sum(misclassified)
    total_samples = len(labels)

    return error_count / total_samples

if __name__ == '__main__':

    # Fixed Hyperparameters (as required by the prompt's implied task)
    # C_fixed = 1
    # T_fixed = 1000
    # NUM_RUNS = 10
    #
    # # 1. Load Data
    # train_data, train_labels, validation_data, validation_labels, test_data, test_labels = helper()
    #
    # # 2. Define the eta_0 values to test (log scale)
    # eta_0_values = np.logspace(-5, 5, 11)  # generate: [1e-05, 1e-04, 0.001, 0.01, 0.1, 1.0, 10.0]
    #
    # # Structure to store results
    # validation_errors = {}
    #
    # # 3. Outer Loop: Iterate through each eta_0 value
    # for eta_0 in eta_0_values:
    #     # List to store the error from each of the 10 runs for the current eta_0
    #     run_errors = []
    #
    #     # Inner Loop: Perform 10 runs for averaging
    #     for run in range(NUM_RUNS):
    #         # A. Train the model using the current parameters
    #         # Note: The random sampling in SGD_hinge ensures a different run each time
    #         w_final = SGD_hinge(train_data, train_labels, C_fixed, eta_0, T_fixed)
    #
    #         # B. Calculate the error on the VALIDATION set
    #         error = get_classification_error(w_final, validation_data, validation_labels)
    #
    #         # C. Store the result
    #         run_errors.append(error)
    #
    #     # 4. Calculate the average error for this eta_0
    #     avg_error = np.mean(run_errors)
    #     validation_errors[eta_0] = avg_error
    #
    #     print(f"Eta_0: {eta_0:.5f} | Average Validation Error over {NUM_RUNS} runs: {avg_error:.4f}")
    #
    # # 5. Find the best eta_0
    # best_eta_0 = min(validation_errors, key=validation_errors.get)
    # print(f"\nOptimal eta_0 (lowest average validation error): {best_eta_0}")
    ###########################################################################
    #Part_B
    ###########################################################################
    # best_eta= 1
    # T_fixed = 1000
    # NUM_RUNS = 10
    #
    # # 1. Load Data
    # train_data, train_labels, validation_data, validation_labels, test_data, test_labels = helper()
    #
    # # 2. Define the eta_0 values to test (log scale)
    # C_values = np.logspace(-5, 5, 11)  # generate: [1e-05, 1e-04, 0.001, 0.01, 0.1, 1.0, 10.0]
    #
    # # Structure to store results
    # validation_errors = {}
    #
    # # 3. Outer Loop: Iterate through each eta_0 value
    # for C in C_values:
    #     # List to store the error from each of the 10 runs for the current eta_0
    #     run_errors = []
    #
    #     # Inner Loop: Perform 10 runs for averaging
    #     for run in range(NUM_RUNS):
    #         # A. Train the model using the current parameters
    #         # Note: The random sampling in SGD_hinge ensures a different run each time
    #         w_final = SGD_hinge(train_data, train_labels, C, best_eta, T_fixed)
    #
    #         # B. Calculate the error on the VALIDATION set
    #         error = get_classification_error(w_final, validation_data, validation_labels)
    #
    #         # C. Store the result
    #         run_errors.append(error)
    #
    #     # 4. Calculate the average error for this eta_0
    #     avg_error = np.mean(run_errors)
    #     validation_errors[C] = avg_error
    #
    #     print(f"C: {C:.5f} | Average Validation Error over {NUM_RUNS} runs: {avg_error:.4f}")
    #
    # # 5. Find the best C
    # best_C= min(validation_errors, key=validation_errors.get)
    # print(f"\n C (lowest average validation error): {best_C}")
    ###############################################################################################
    #PART_C+D
    ###############################################################################################
    best_C = 0.0001
    best_eta= 1
    T = 20000
    NUM_RUNS = 10

    # 1. Load Data
    train_data, train_labels, validation_data, validation_labels, test_data, test_labels = helper()
    w_final = SGD_hinge(train_data, train_labels, best_C, best_eta, T)
    # Reshape the 784-D vector into a 28x28 matrix (image)
    image_matrix = w_final.reshape((28, 28))

    # Display the image using matplotlib
    plt.figure(figsize=(6, 6))
    plt.imshow(image_matrix, interpolation='nearest', cmap='coolwarm')
    plt.title(f"Visualizing Weight Vector (w): Separates '0' vs '8'\n(C={best_C}, $\\eta_0$={best_eta}, T={T})")
    plt.colorbar(label='Weight Magnitude')
    plt.xlabel('Positive Weights favor "8", Negative Weights favor "0"')

    plt.show()

    # 4. Evaluate performance on the TEST set (optional, but good practice)
    test_error = get_classification_error(w_final, test_data, test_labels)
    print(f"\nFinal Test Error (T={T}): {test_error:.4f}")
    print(f"Final Test Accuracy: {1 - test_error:.4f}")




