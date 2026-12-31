import matplotlib.pyplot as plt
import numpy as np
from backprop_network import Network
from backprop_data import load_as_matrix_with_labels


def run_part_b():
    print("Running Part (b): Comparing Learning Rates with enhanced colors...")
    # Use a professional plotting style
    plt.style.use('seaborn-v0_8-muted')

    x_tr, y_tr, x_te, y_te = load_as_matrix_with_labels(10000, 2500)
    lrs = [0.001, 0.01, 0.1, 1, 10]

    # Custom high-contradst colors
    colors = ['#4E79A7', '#F28E2B', '#E15759', '#76B7B2', '#59A14F']

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))

    for i, lr in enumerate(lrs):
        net = Network([784, 40, 10])
        _, costs, _, t_acc, v_acc = net.train(x_tr, y_tr, 30, 10, lr, x_te, y_te)

        ax1.plot(t_acc, label=f'LR={lr}', color=colors[i], linewidth=2)
        ax2.plot(costs, label=f'LR={lr}', color=colors[i], linewidth=2)
        ax3.plot(v_acc, label=f'LR={lr}', color=colors[i], linewidth=2)

    ax1.set_title("Training Accuracy", fontsize=14, fontweight='bold')
    ax2.set_title("Training Loss", fontsize=14, fontweight='bold')
    ax3.set_title("Test Accuracy", fontsize=14, fontweight='bold')

    for ax in [ax1, ax2, ax3]:
        ax.legend(loc='best', frameon=True)
        ax.grid(True, linestyle='--', alpha=0.7)
        ax.set_xlabel("Epochs")
        ax.set_ylim(bottom=0)  # Helps show the scale better

    plt.tight_layout()
    plt.show()

# --- Part C: Full Training ---
def run_part_c():
    print("\n--- Running Part (C): Training on Full Dataset ---")
    # Load all 50,000 training images
    x_train, y_train, x_test, y_test = load_as_matrix_with_labels(50000, 10000)
    net = Network([784, 40, 10])  # 1 hidden layer with 40 units
    # Standard parameters: 30 epochs, batch size 10, learning rate 0.1
    net.train(x_train, y_train, 30, 10, 0.1, x_test, y_test)

# --- Part D: Linear Classifier Visualization ---
def run_part_d():
    print("\n--- Running Part (D): Linear Weights (Instruction Version) ---")
    x_train, y_train, x_test, y_test = load_as_matrix_with_labels(50000, 10000)

    net = Network([784, 10])
    net.train(x_train, y_train, 30, 10, 0.1, x_test, y_test)

    W = net.parameters['W1']

    plt.figure(figsize=(12, 5))
    for i in range(10):
        plt.subplot(2, 5, i + 1)

        # Exact command from your instructions:
        # We use cmap='gray' so it looks like the original MNIST digits
        plt.imshow(np.reshape(W[i], (28, 28)), interpolation='nearest', cmap='gray')

        plt.title(f"Digit {i}")
        plt.axis('off')

    plt.suptitle("Part (D): 10 Rows of W Reshaped to 28x28")
    plt.show()

# --- Part E: Improved Network (The "Bonus") ---
def run_part_e():
    print("\n--- Running Part (E): Improved Performance ---")
    x_train, y_train, x_test, y_test = load_as_matrix_with_labels(50000, 10000)
    # To improve accuracy, we increase the hidden layer size or add a second hidden layer
    # We also decrease the learning rate slightly for better convergence
    net = Network([784, 100, 10])
    net.train(x_train, y_train, 50, 10, 0.05, x_test, y_test)

if __name__ == "__main__":
    run_part_b()  # Run learning rate plots
    run_part_d()  # Run weight visualization
    run_part_c()  # Run on increased number of training data .
    run_part_e()  # Run Improved neural arch and incresed number of hiddem layers  and the number of training units