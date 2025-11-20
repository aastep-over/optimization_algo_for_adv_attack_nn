import numpy as np
from matplotlib import pyplot as plt
import heapq
from typing import Callable




class FW:
    def __init__(self, f: Callable[[np.ndarray], float], grad_f: Callable[[np.ndarray], np.ndarray], p: float, r: int): 
        
        self.f = f
        self.grad_f = grad_f
        self.p = p
        self.r = r
    
    def armijo_linesearch(self, x_k, d_k, g_k, alpha_0=1, rho=0.1, beta=0.8):
        """
        Parameters:
        g_k (numpy array): Gradient of the objective function at x_k.
        x_k (numpy array): Current point.
        d_k (numpy array): Descent direction.
        alpha_0 (float): Initial step size.
        rho (float): Parameter for sufficient decrease condition.
        beta (float): Step size reduction factor.

        Returns:
        alpha (float): Suitable step size.
        """
        f_x_k = self.f(x_k)
        alpha = alpha_0
        while self.f(x_k + alpha * d_k) > f_x_k + rho * alpha * np.dot(g_k, d_k):
            if alpha < 1e-20:
                break
            alpha *= beta

        return alpha
    
    def linear_minimization_oracle(self, x_k: np.ndarray, g_k: np.ndarray) -> np.ndarray: #r=radius of lp-ball
        
        if self.p < 1:
            raise ValueError('p should be greater than or equal to 1')
        
        #To avoid division by zero
        if np.linalg.norm(g_k, self.p) == 0:
            return np.zeros_like(x_k)
               
        if self.p == 1:
            idx = np.argmax(np.abs(g_k))
            s_k = np.zeros_like(x_k)
            s_k[idx] = - np.sign(g_k[idx]) * self.r

        elif self.p == 2:
            s_k = (- g_k / np.linalg.norm(g_k, 2)) * self.r
        
        elif self.p == np.inf:
            s_k = - np.sign(g_k) * self.r
        
        else:
            q = self.p / (self.p - 1)
            s_k = (- np.sign(g_k) * np.power(np.abs(g_k), q-1)) / (np.linalg.norm(g_k, q)) ** (q-1)
            s_k = s_k * self.r


        return s_k


    def frank_wolfe(self, x0: np.ndarray, f_opt, step='fixed', step_size=0.1, max_iter=100, epsilon=1e-5) -> np.ndarray:
        atoms = []################################################################################################################
        error = []
        duality_gap = []
        x_k = x0
        for k in range(max_iter):
            
        
            #LMO: descent direction
            g_k = self.grad_f(x_k)
            s_k = self.linear_minimization_oracle(x_k, g_k)
            d_k = s_k - x_k

            atoms.append(s_k)################################################################################################################

            #Check if dual gap sufficient
            gap_FW = np.dot(d_k, -g_k)
            if gap_FW <= epsilon:
                print('breaking at', k)
                break
            
            #Step size selection
            if step == 'fixed':
                gamma_k = step_size

            elif step == 'diminishing':
                gamma_k = 2 / (k + 2)

            elif step == 'linesearch':
                gamma_k = self.armijo_linesearch(x_k, d_k, g_k)
            
            else:
                raise ValueError('step should be one of the following: fixed, diminishing, linesearch')

            #Update
            x_k = x_k + gamma_k * d_k

            #for plotting
            if f_opt is not None:
                error.append(self.f(x_k) - f_opt) # primal error: f(x_k) - f(x_opt)
            duality_gap.append(gap_FW) # when optimal not known, use FW gap certificate for error bound   

        return x_k, error, duality_gap, atoms