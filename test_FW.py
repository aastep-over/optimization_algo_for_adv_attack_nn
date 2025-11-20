import numpy as np
from matplotlib import pyplot as plt
import heapq
from typing import Callable
from constrained_optimizers import *

#MSE tests
A = np.random.normal(10, 7, size=(20, 10))
b = np.random.normal(3, 5, size=(20))

def f(x):
    m = A.shape[0]
    return 0.5 * 1/m * np.linalg.norm(A @ x - b, 2) ** 2
def grad_f(x):
    m = A.shape[0]
    return 1/m * A.T @ (A @ x - b)

p = 2
x_opt = np.linalg.inv(A.T @ A) @ A.T @ b
f_opt = f(x_opt)
print('f_opt =', f_opt)
print('x_opt =', x_opt, np.linalg.norm(x_opt, p))

r = 1
x0 = np.random.uniform(high=1, size=A.shape[1])
while np.linalg.norm(x0, p) > 1:
    x0 = np.random.uniform(size=x0.shape[0])
print('x0 =', x0, np.linalg.norm(x0, p))
print('f(x0) =', f(x0))

#classic frank wolfe
# optimizer_FW = FW(f, grad_f, x0, p, r)
# x_FW, error_FW = optimizer_FW.frank_wolfe(f_opt, step='linesearch', step_size=0.1, max_iter=1000)
# print('f(x)', f(x_FW))
# print('x_FW =', x_FW, np.linalg.norm(x_FW, p))

#away frank wolfe
# optimizer_AFW = AFW(f, grad_f, x0, p, r)
# x_AFW, error_AFW = optimizer_AFW.away_frank_wolfe(f_opt, step='linesearch', step_size=0.1, max_iter=1000)
# print('f(x)', f(x_AFW))
# print('x_AFW =', x_AFW, np.linalg.norm(x_AFW, p))

#pairwise frank wolfe
# optimizer_PFW = PFW(f, grad_f, x0, p, r)
# x_PFW, error_PFW = optimizer_PFW.pairwise_frank_wolfe(f_opt, step='linesearch', step_size=0.1, max_iter=1000)
# print('f(x)', f(x_PFW))
# print('x_PFW =', x_PFW, np.linalg.norm(x_PFW, p))

#projected gradient descent
optimizer_PGD = PGD(f, grad_f, x0, p, r)
x_PGD, error_PGD = optimizer_PGD.projected_gradient_descent(f_opt, s=0.1, max_iter=1000)
print('f(x)', f(x_PGD))
print('x_PGD =', x_PGD, np.linalg.norm(x_PGD, p))