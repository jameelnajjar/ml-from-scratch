import numpy as np
from scipy.special import softmax, logsumexp


class Network(object):
    def __init__(self, sizes):
        self.num_layers = len(sizes) - 1
        self.sizes = sizes
        self.parameters = {}
        for l in range(1, len(sizes)):
            # He initialization
            self.parameters['W' + str(l)] = np.random.randn(sizes[l], sizes[l - 1]) * np.sqrt(2. / sizes[l - 1])
            self.parameters['b' + str(l)] = np.zeros((sizes[l], 1))

    def relu(self, x):
        return np.maximum(0, x)

    def relu_derivative(self, x):
        return (x > 0).astype(float)

    def cross_entropy_loss(self, logits, y_true):
        m = y_true.shape[0]
        # Stability trick for softmax
        log_probs = logits - logsumexp(logits, axis=0)
        y_one_hot = np.eye(10)[y_true].T
        return -np.sum(y_one_hot * log_probs) / m

    def cross_entropy_derivative(self, logits, y_true):
        m = y_true.shape[0]
        probs = softmax(logits, axis=0)
        y_one_hot = np.eye(10)[y_true].T
        return (probs - y_one_hot) / m

    def forward_propagation(self, X):
        forward_outputs = []
        z = X
        for l in range(1, self.num_layers):
            W, b = self.parameters['W' + str(l)], self.parameters['b' + str(l)]
            v = np.dot(W, z) + b
            z_next = self.relu(v)
            forward_outputs.append((z, v))
            z = z_next
        # Output layer
        W_L, b_L = self.parameters['W' + str(self.num_layers)], self.parameters['b' + str(self.num_layers)]
        ZL = np.dot(W_L, z) + b_L
        forward_outputs.append((z, ZL))
        return ZL, forward_outputs

    def backpropagation(self, ZL, Y, forward_outputs):
        grads = {}
        m = Y.shape[0]
        dv = self.cross_entropy_derivative(ZL, Y)
        for l in range(self.num_layers, 0, -1):
            z_prev, v = forward_outputs[l - 1]
            grads["dW" + str(l)] = np.dot(dv, z_prev.T)
            grads["db" + str(l)] = np.sum(dv, axis=1, keepdims=True)
            if l > 1:
                dz = np.dot(self.parameters["W" + str(l)].T, dv)
                # Chain rule through ReLU using v from the previous layer
                dv = dz * self.relu_derivative(forward_outputs[l - 2][1])
        return grads

    def sgd_step(self, grads, learning_rate):
        for l in range(1, self.num_layers + 1):
            self.parameters["W" + str(l)] -= learning_rate * grads["dW" + str(l)]
            self.parameters["b" + str(l)] -= learning_rate * grads["db" + str(l)]
        return self.parameters

    def calculate_accuracy(self, y_pred, y_true):
        return np.sum(y_pred == y_true) / len(y_true)

    def train(self, x_train, y_train, epochs, batch_size, learning_rate, x_test, y_test):
        train_costs, train_accs, test_accs = [], [], []
        for epoch in range(epochs):
            costs, acc = [], []
            p = np.random.permutation(x_train.shape[1])
            xs, ys = x_train[:, p], y_train[p]
            for i in range(0, x_train.shape[1], batch_size):
                xb, yb = xs[:, i:i + batch_size], ys[i:i + batch_size]
                zl, cache = self.forward_propagation(xb)
                costs.append(self.cross_entropy_loss(zl, yb))
                self.parameters = self.sgd_step(self.backpropagation(zl, yb, cache), learning_rate)
                acc.append(np.sum(np.argmax(zl, axis=0) == yb) / xb.shape[1])

            zl_t, _ = self.forward_propagation(x_test)
            t_acc = self.calculate_accuracy(np.argmax(zl_t, axis=0), y_test)
            train_costs.append(np.mean(costs))
            train_accs.append(np.mean(acc))
            test_accs.append(t_acc)
            print(f"Epoch {epoch + 1}: Train Acc {np.mean(acc):.4f}, Test Acc {t_acc:.4f}")
        return self.parameters, train_costs, [], train_accs, test_accs