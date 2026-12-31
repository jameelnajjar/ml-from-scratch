#################################
# Your name: jameelnajjar
#################################

import numpy as np
import matplotlib.pyplot as plt
from intervals import find_best_interval


class Assignment2(object):
    """Assignment 2 skeleton.

    This class implements the empirical risk minimization (ERM) experiments
    for the intervals hypothesis class.
    """

    def sample_from_D(self, m):
        """Sample m data samples from D.
        Input: m - an integer, the size of the data sample.

        Returns: np.ndarray of shape (m,2) :
                A two dimensional array of size m that contains the pairs where drawn from the distribution P.
        """
        # Initialize array for (x, y) pairs
        arr = np.zeros((m, 2))
        for i in range(m):
            # Sample x uniformly from [0, 1]
            x = np.random.rand()
            arr[i, 0] = x
            # Sample y based on the conditional probability P(Y|X) defined in calc_y
            arr[i, 1] = self.calc_y(x)
        return arr

    def experiment_m_range_erm(self, m_first, m_last, step, k, T):
        """Runs the ERM algorithm.
        Calculates the empirical error and the true error.
        Plots the average empirical and true errors.

        NOTE: This experiment varies the sample size 'm' while keeping 'k' fixed.
        It helps visualize how error decreases as we get more data (sample complexity).
        """
        num_m = ((m_last - m_first) // step) + 1
        results = np.zeros((num_m, 2))

        print(f"Starting Experiment M-Range (k={k}, T={T})...")

        for idx, m in enumerate(range(m_first, m_last + 1, step)):
            # Optional: Print progress to console
            # print(f"  > Processing m={m}...", end='\r')
            erm_e = 0.0
            erm_p = 0.0
            for t in range(T):
                data = self.sample_from_D(m)
                # Data must be sorted for the DP algorithm
                sorted_data = data[data[:, 0].argsort()]

                # Find best intervals using the imported DP function
                intervals_arr, err = find_best_interval(sorted_data[:, 0], sorted_data[:, 1], k)

                erm_e += err
                erm_p += self.true_error(intervals_arr)

            # Average the errors over T trials
            # Empirical error is count/m
            results[idx, 0] = erm_e / (T * m)
            results[idx, 1] = erm_p / T

        print(f"  > Experiment M-Range Complete.")
        return results

    def experiment_k_range_erm(self, m, k_first, k_last, step):
        """Finds the best hypothesis for k= 1,2,...,10.
        Plots the empirical and true errors as a function of k.

        NOTE: This experiment varies the complexity 'k' while keeping 'm' fixed.
        It helps visualize the bias-variance tradeoff (approximation error vs estimation error).
        """
        print(f"Starting Experiment K-Range (m={m})...")

        # Generate ONE sample of size m for this entire experiment loop
        data = self.sample_from_D(m)
        sorted_data = data[data[:, 0].argsort()]

        num_k = ((k_last - k_first) // step) + 1
        results = np.zeros((num_k, 2))
        k_values = []

        for idx, k in enumerate(range(k_first, k_last + 1, step)):
            # print(f"  > Processing k={k}...", end='\r')

            # Run ERM for this specific k
            intervals_arr, err = find_best_interval(sorted_data[:, 0], sorted_data[:, 1], k)

            erm_e = err
            erm_p = self.true_error(intervals_arr)

            results[idx, 0] = erm_e / m
            results[idx, 1] = erm_p
            k_values.append(k)

        print(f"  > Experiment K-Range Complete.")

        # Returning the best k based on empirical error is trivial (usually largest k),
        # but the function signature asks for "The best k value according to the ERM algorithm".
        # Usually ERM simply picks the one with min training error.
        best_k_index = np.argmin(results[:, 0])
        best_k = k_values[best_k_index]

        return results, k_values

    def cross_validation(self, m):
        """Finds a k that gives a good test error.
        Input: m - an integer, the size of the data sample.

        Returns: The best k value (an integer) found by the cross validation algorithm.

        NOTE: Implementation uses a simple validation split (80% train, 20% test).
        We shuffle the data, train on 80%, and evaluate on the remaining 20%.
        We do this for k=1 to 10 and pick the k with the lowest validation error.
        """
        print(f"Starting Cross Validation (m={m})...")

        # 1. Generate Data
        data = self.sample_from_D(m)

        # 2. Shuffle and Split Data
        # Using 80% for training and 20% for validation (testing)
        train_size = int(m * 0.8)
        idx = np.random.permutation(m)
        train_data = data[idx[:train_size]]
        test_data = data[idx[train_size:]]

        # 3. Sort training data (Required for DP algorithm)
        sorted_train_data = train_data[train_data[:, 0].argsort()]

        min_err = 1.0
        best_k = -1
        k_vals = []
        val_errors = []

        # 4. Iterate through complexity parameter k
        for k in range(1, 11):
            # Train: Find best hypothesis on training set
            intervals_arr, _ = find_best_interval(sorted_train_data[:, 0], sorted_train_data[:, 1], k)

            # Validate: Check error on the held-out test set
            cur_err = self.calc_inter_err(intervals_arr, test_data)

            k_vals.append(k)
            val_errors.append(cur_err)

            # Track the best k
            if cur_err < min_err:
                min_err = cur_err
                best_k = k

        print(f"  > Cross Validation Complete. Best k={best_k} with error={min_err:.4f}")

        # Optional: You might want to return the errors too for plotting,
        # but the signature says return best k.
        return best_k, k_vals, val_errors

    #################################
    # Helper Methods
    #################################

    def calc_y(self, x):
        """Calculates the label y for a given x based on the distribution P(Y|X)."""
        p = np.random.rand()
        # Define the regions for S1 (where P(Y=1) = 0.8)
        if x < 0.2 or (0.4 <= x < 0.6) or (0.8 <= x <= 1.0):
            if p <= 0.8:
                return 1
        # Regions for S2 (where P(Y=1) = 0.1)
        else:
            if p <= 0.1:
                return 1
        return 0

    def true_error(self, intervals):
        """Calculates the true error of a given hypothesis (set of intervals)
        by integrating over the known distribution.
        """
        err = 0.0
        # Define the distribution pieces: (start, end, P(Y=1))
        pieces = [
            (0.0, 0.2, 0.8),  # p = 0.8
            (0.2, 0.4, 0.1),  # p = 0.1
            (0.4, 0.6, 0.8),
            (0.6, 0.8, 0.1),
            (0.8, 1.0, 0.8),
        ]

        for a, b, p in pieces:
            piece_len = b - a

            # Calculate length of intersection between this piece and the hypothesis intervals
            inside_len = 0.0
            for l, u in intervals:
                left = max(l, a)
                right = min(u, b)
                if right > left:
                    inside_len += (right - left)

            outside_len = piece_len - inside_len

            # Error calculation logic:
            # If h(x)=1 (inside interval), we error if y=0. Prob(y=0) = 1-p.
            # If h(x)=0 (outside interval), we error if y=1. Prob(y=1) = p.

            err += inside_len * (1 - p)
            err += outside_len * p

        return err

    def calc_inter_err(self, intervals, test):
        """Calculates the empirical error of a hypothesis on a test set."""
        wrong = 0.0
        for x, y in test:
            pred = 0  # Default prediction 0
            for inter in intervals:
                # Check if x is inside any interval
                if inter[0] <= x <= inter[1]:
                    pred = 1
                    break
                # Optimization: if x < interval start, it can't be in subsequent intervals (if sorted)
                # But intervals here might not be sorted by find_best_interval return, careful.
                # The DP return says 'best = sorted(best)', so this optimization is valid.
                if x < inter[0]:
                    break

            if y != pred:
                wrong += 1
        return wrong / len(test)

    #################################


if __name__ == '__main__':
    ass = Assignment2()
    ass.experiment_m_range_erm(10, 100, 5, 3, 100)
    """ plot 1:
    x = np.arange(10, 101, 5)
    plt.plot(x, res[:,0], label='Empirical error', color='blue', linestyle='-')
    plt.plot(x, res[:,1], label='True error', color='black', linestyle='--')
    plt.xlabel("sample size")
    plt.title(f'ERM: empirical vs true error (k={3})')
    plt.legend()
    plt.show()
    """
    ass.experiment_k_range_erm(1500, 1, 10, 1)
    """ plot 2:
    x = np.arange(1, 11, 1)
    plt.plot(x, res[:,0], label='Empirical error', color='blue', linestyle='-')
    plt.plot(x, res[:,1], label='True error', color='black', linestyle='--')
    plt.xlabel("k size")
    plt.title(f'ERM: empirical vs true error')
    plt.legend()
    plt.show()
    """
    print(ass.cross_validation(1500))
