import numpy as np
import math
import matplotlib.pyplot as plt
from sklearn import svm, datasets


def plot_results(models, titles, X, y, plot_sv=False):
    # Set-up 2x2 grid for plotting.
    fig, sub = plt.subplots(1, len(titles))  # 1, len(list(models)))

    X0, X1 = X[:, 0], X[:, 1]
    xx, yy = make_meshgrid(X0, X1)

    if len(titles) == 1:
        sub = [sub]
    else:
        sub = sub.flatten()
    for clf, title, ax in zip(models, titles, sub):
        # print(title)
        plot_contours(ax, clf, xx, yy, cmap=plt.cm.coolwarm, alpha=0.8)
        ax.scatter(X0, X1, c=y, cmap=plt.cm.coolwarm, s=20, edgecolors="k")
        if plot_sv:
            sv = clf.support_vectors_
            ax.scatter(sv[:, 0], sv[:, 1], c='k', s=60)

        ax.set_xticks(())
        ax.set_yticks(())
        ax.set_title(title)
        ax.set_aspect('equal', 'box')
    fig.tight_layout()
    plt.show()


def make_meshgrid(x, y, h=0.02):
    """Create a mesh of points to plot in

    Parameters
    ----------
    x: data to base x-axis meshgrid on
    y: data to base y-axis meshgrid on
    h: stepsize for meshgrid, optional

    Returns
    -------
    xx, yy : ndarray
    """
    x_min, x_max = x.min() - 1, x.max() + 1
    y_min, y_max = y.min() - 1, y.max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    return xx, yy


def plot_contours(ax, clf, xx, yy, **params):
    """Plot the decision boundaries for a classifier.

    Parameters
    ----------
    ax: matplotlib axes object
    clf: a classifier
    xx: meshgrid ndarray
    yy: meshgrid ndarray
    params: dictionary of params to pass to contourf, optional
    """
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    out = ax.contourf(xx, yy, Z, **params)
    return out

C_hard = 1000000.0  # SVM regularization parameter
C = 10
n = 100



# Data is labeled by a circle

radius = np.hstack([np.random.random(n), np.random.random(n) + 1.5])
angles = 2 * math.pi * np.random.random(2 * n)
X1 = (radius * np.cos(angles)).reshape((2 * n, 1))
X2 = (radius * np.sin(angles)).reshape((2 * n, 1))

X = np.concatenate([X1,X2],axis=1)
y = np.concatenate([np.ones((n,1)), -np.ones((n,1))], axis=0).reshape([-1])

if __name__ == '__main__':
#     #Part A
#     # C=10 is the regularization parameter for all models
#
#     model_linear = svm.SVC(kernel='linear', C=10)
#
#     # degree=2 homogeneous polynomial
#     model_poly2 = svm.SVC(kernel='poly', degree=2, coef0=0, C=10)
#
#     # degree=3 homogeneous polynomial
#     model_poly3 = svm.SVC(kernel='poly', degree=3, coef0=0, C=10)
#
#     # List of models and titles for the plotting function
#     models = [model_linear.fit(X, y), model_poly2.fit(X, y), model_poly3.fit(X, y)]
#     titles = ['Linear Kernel', 'Poly Degree 2 (Homog)', 'Poly Degree 3 (Homog)']
#
#
#     plot_results(models, titles, X, y)
#
#     #Part (b) with non-homogeneous kernels
#     #Set coef0=1 to make them non-homogeneous
#
#     model_linear = svm.SVC(kernel='linear', C=10)
#
#     # degree=2 non-homogeneous polynomial
#     model_poly2_non = svm.SVC(kernel='poly', degree=2, coef0=1, C=10)
#
#     # degree=3 non-homogeneous polynomial
#     model_poly3_non = svm.SVC(kernel='poly', degree=3, coef0=1, C=10)
#
#     # List of models and titles
#     models = [
#         model_linear.fit(X, y),
#         model_poly2_non.fit(X, y),
#         model_poly3_non.fit(X, y)
#     ]
#     titles = [
#         'Linear Kernel',
#         'Poly Degree 2 (Non-Homog)',
#         'Poly Degree 3 (Non-Homog)'
#     ]
#
#     # Plot the results
#     plot_results(models, titles, X, y)
#     # Part C
#     y_noisy = y.copy()
#
#     # Logic: If the label is -1, flip it to 1 with 10% probability
#     for i in range(len(y_noisy)):
#         if y_noisy[i] == -1:
#             if np.random.random() < 0.1:
#                 y_noisy[i] = 1
#     # 1. Non-homogeneous Poly Degree 2
#     model_poly_noise = svm.SVC(kernel='poly', degree=2, coef0=1, C=10, gamma='auto')
#
#     # 2. RBF Kernel with gamma = 10
#     model_rbf_noise = svm.SVC(kernel='rbf', gamma=10, C=10)
#
#     # Fit both on the NOISY labels
#     models_c = [model_poly_noise.fit(X, y_noisy), model_rbf_noise.fit(X, y_noisy)]
#     titles_c = ['Poly Degree 2 (Noisy)', 'RBF gamma=10 (Noisy)']
#
# plot_results(models_c, titles_c, X, y_noisy)
# plt.savefig('svm_results.png')
    print("Plot saved as svm_results.png")