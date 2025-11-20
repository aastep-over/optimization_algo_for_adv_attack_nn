import numpy as np
from matplotlib import pyplot as plt
import heapq
from typing import Callable


class FW:
    def __init__(self, f: Callable[[np.ndarray], float], grad_f: Callable[[np.ndarray], np.ndarray], x0: np.ndarray, p: float, r: int):
        self.f = f
        self.grad_f = grad_f
        self.x0 = x0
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


    def frank_wolfe(self, f_opt: float, step='fixed', step_size=0.1, max_iter=100, epsilon=1e-5) -> np.ndarray:
        error = []
        x_k = self.x0
        for k in range(max_iter):
        
            #LMO: descent direction
            g_k = self.grad_f(x_k)
            s_k = self.linear_minimization_oracle(x_k, g_k)
            d_k = s_k - x_k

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
            else:
                error.append(gap_FW) # when optimal not known, use FW gap certificate for error bound   

        return x_k, error
    

class AFW(FW):
    def __init__(self, f: Callable[[np.ndarray], float], grad_f: Callable[[np.ndarray], np.ndarray], x0: np.ndarray, p: float, r: int):
        super().__init__(f, grad_f, x0, p, r)
        self.heap = [] #stores directional derivatives with atoms in the active set
        self.active_set = [] #list of atoms in the active set
    
    
    def update_active_set(self, v_k: np.ndarray, s_k: np.ndarray, g_k: np.ndarray, gamma: float, active_set: list, direction: np.ndarray):
        new_heap = []
        atoms_to_remove_idx = []
        
        if direction == 'FW':
            s_k_in_active_set = False
            for i, atom in enumerate(active_set): #for atom in active_set:
                if (atom[0] == s_k).all(): #check if s_k is already in the active set
                    s_k_in_active_set = True
            
                atom[1] = (1 - gamma) * atom[1]  #update the coefficients of the current atoms  

                if atom[1] == 0:
                    atoms_to_remove_idx.append(i)
                else:
                    # Update the heap with the new directional derivatives
                    gradient_value = np.dot(atom[0], g_k)
                    try:
                        heapq.heappush(new_heap, (-gradient_value, atom[0]))
                    except ValueError:
                        continue
                    

            # Add the new atom to the active set
            if not s_k_in_active_set:
                active_set.append([s_k, gamma])
                gradient_value = np.dot(s_k, g_k)
                try:
                    heapq.heappush(new_heap, (-gradient_value, s_k))
                except ValueError:
                        pass

        elif direction == 'away':
            for i, atom in enumerate(active_set):
                if (atom[0] == v_k).all():
                    atom[1] = (1 + gamma) * atom[1] - gamma #update the coefficients of the current atoms
                    if atom[1] == 0:
                        atoms_to_remove_idx.append(i)
                        continue
                else:
                    atom[1] = (1 + gamma) * atom[1] #update the coefficients of the current atoms
                
                # Update the heap with the new directional derivatives
                gradient_value = np.dot(atom[0], g_k)
                try:
                    heapq.heappush(new_heap, (-gradient_value, atom[0]))
                except ValueError:
                        continue

        else:
            raise ValueError("Invalid direction")
        
        # Remove atoms with zero coefficients from the active set    
        active_set = [atom for i, atom in enumerate(active_set) if i not in atoms_to_remove_idx]   

        return active_set, new_heap


    def away_frank_wolfe(self, f_opt: float, step='fixed', step_size=0.1, max_iter=100, epsilon=1e-5) -> np.ndarray:
            error = []
            x_k = self.x0
            self.active_set.append([x_k, 1]) #initialise active set
            heapq.heappush(self.heap, (-np.dot(self.grad_f(self.x0), self.x0), self.x0)) #initialise away gap heap
            g_k = self.grad_f(self.x0)
            for k in range(max_iter):
            
                #LMO: descent direction
                s_k = self.linear_minimization_oracle(x_k, g_k)
                d_k_FW = s_k - x_k #FW direction
                
                #Check if dual gap sufficient
                gap_FW = np.dot(d_k_FW, -g_k)
                if gap_FW <= epsilon:
                    print('breaking at', k)
                    break
                
                #Away Direction
                v_k = self.heap[0][1]
                d_k_A = x_k - v_k

                #Check max gap
                gap_A = np.dot(d_k_A, -g_k)
                if gap_A > gap_FW:
                    d_k = d_k_A

                    #set gamma_max as coefficient of the largest active set atom(away atom)
                    i = 0
                    while (i < len(self.active_set)) and (self.active_set[i][0] != v_k).any():                                                                                    
                        i += 1 
                    gamma_max = self.active_set[i][1] / (1 - self.active_set[i][1])
                    linesearch_direction = 'away'
                else:
                    d_k = d_k_FW
                    gamma_max = 1
                    linesearch_direction = 'FW'
                    
                #Step size selection
                if step == 'fixed':
                    gamma_k = step_size

                elif step == 'diminishing':
                    gamma_k = 2 / (k + 2)

                elif step == 'linesearch':
                    gamma_k = self.armijo_linesearch(x_k, d_k, g_k, alpha_0=gamma_max)
                
                else:
                    raise ValueError('step should be one of the following: fixed, diminishing, linesearch')
                
                #Update
                x_k = x_k + gamma_k * d_k
                g_k = self.grad_f(x_k)

                #Update active set           
                self.active_set, self.heap = self.update_active_set(v_k, s_k, g_k, gamma_k, self.active_set, linesearch_direction) #Do class implementation
                
                #for plotting
                if f_opt is not None:
                    error.append(self.f(x_k) - f_opt) # primal error: f(x_k) - f(x_opt)
                else:
                    error.append(gap_FW) # when optimal not known, use FW gap certificate for error bound

            return x_k, error


class PFW(FW):

    def __init__(self, f: Callable[[np.ndarray], float], grad_f: Callable[[np.ndarray], np.ndarray], x0: np.ndarray, p: float, r: int):
        super().__init__(f, grad_f, x0, p, r)
        self.heap = [] #stores directional derivatives with atoms in the active set
        self.active_set = [] #maintain active set of atoms of the Domain
    
    def update_active_set(self, v_k: np.ndarray, s_k: np.ndarray, g_k: np.ndarray, gamma: float, active_set: list) -> list:
        new_heap = []
        atoms_to_remove_idx = []
        
        s_k_in_active_set = False
        for i, atom in enumerate(active_set): #for atom in active_set:
            if (atom[0] == s_k).all(): #check if s_k is already in the active set
                s_k_in_active_set = True
                atom[1] += gamma
            elif (atom[0] == v_k).all():
                atom[1] -= gamma
                if atom[1] <= 0:
                    atoms_to_remove_idx.append(i)
                    continue
        
            try:
                # Update the heap with the new directional derivatives
                gradient_value = np.dot(atom[0], g_k)
                heapq.heappush(new_heap, (-gradient_value, atom[0]))        
            except ValueError:
                continue
        
        if not s_k_in_active_set:
            active_set.append([s_k, gamma])
            try:
                # Update the heap with the new directional derivatives
                gradient_value = np.dot(s_k, g_k)
                heapq.heappush(new_heap, (-gradient_value, s_k))        
            except ValueError:
                pass
        
        # Remove atoms with zero coefficients from the active set
        active_set = [atom for i, atom in enumerate(active_set) if i not in atoms_to_remove_idx]   

        return active_set, new_heap
    
    def pairwise_frank_wolfe(self, f_opt: float, step='fixed', step_size=0.1, max_iter=100, epsilon=1e-5) -> np.ndarray:
        error = []
        x_k = self.x0
        self.active_set.append([self.x0, 1]) #maintain active set of atoms of the Domain
        g_k = self.grad_f(x_k)
        heapq.heappush(self.heap, (-np.dot(g_k, x_k), x_k)) #initialise away gap heap
        
        for k in range(max_iter):
            #LMO: descent direction
            s_k = self.linear_minimization_oracle(x_k, g_k) 
            d_k_FW = s_k - x_k #FW direction
            
            #Check if dual gap sufficient
            gap_FW = np.dot(d_k_FW, -g_k)
            if gap_FW <= epsilon:
                print('breaking at', k)
                break
            
            #Away Direction
            v_k = self.heap[0][1]
            d_k_A = x_k - v_k
            
            #Pairwise Step
            d_k = d_k_FW + d_k_A

            #Step size selection
            if step == 'fixed':
                gamma_k = step_size

            elif step == 'diminishing':
                gamma_k = 2 / (k + 2)

            else:
                i = 0
                while (i < len(self.active_set)) and (self.active_set[i][0] != v_k).any():
                    i += 1
                gamma_max = self.active_set[i][1]
                gamma_k = self.armijo_linesearch(x_k, d_k, g_k, alpha_0=gamma_max)
            
            #Update the iterate
            x_k = x_k + gamma_k * d_k
            g_k = self.grad_f(x_k)
            
            #Update active set           
            self.active_set, self.heap = self.update_active_set(v_k, s_k, g_k, gamma_k, self.active_set) 

            #for plotting
            if f_opt is not None:
                error.append(self.f(x_k) - f_opt) # primal error: f(x_k) - f(x_opt)
            else:
                error.append(gap_FW) # when optimal not known, use FW gap certificate for error bound

        return x_k, error
        

class PGD:
    def __init__(self, f, grad_f, x0, p, r):
        self.f = f
        self.grad_f = grad_f
        self.x0 = x0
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
    
    def project_on_simplex(self, x):
        #Track coordinates potentially larger than \tau
        v = [x[0]]
        v_hat = []
        delta = x[0] - self.r #delta is lower bound to \tau

        #first pass to to find delta
        for i in range(len(x)):
            if x[i] > delta:
                delta += (x[i] - delta) / (len(v) + 1)

                #refinement to improve delta
                if delta > x[i] - self.r:
                    v.append(x[i])
                else:
                    v_hat += v
                    v = [x[i]]
                    delta = x[i] - self.r
        
        #cleaning step to restore properties of v and delta
        if len(v_hat) > 0:
            for y in v_hat:
                if y > delta:
                    v.append(y)
                    delta += (y - delta) / len(v)
        
        #removing elements less than delta from v
        while True:
            coordinates_to_remove = []
            n = len(v)
            for i in range(n):
                if v[i] <= delta:
                    coordinates_to_remove.append(v[i])
                    delta += (delta - v[i]) / n

            v = [x for x in v if x not in coordinates_to_remove]
            if len(v) == n:
                break
        #set correct value of tau
        tau = delta

        #projecting x
        x_hat = [max(y - tau, 0) for y in x]

        return np.array(x_hat)
    
    def projection_operator(self, x, y, z):
    
        pi = np.dot((x - y), (y - z))
        distance_xy = np.dot((x - y), (x - y)) ##  mu = ||x - y||^2
        distance_yz = np.dot((y - z), (y - z)) ##  v = ||y - z||^2
        rho = distance_xy * distance_yz - pi * pi

        if rho == 0 and pi >= 0:
            return z
        elif rho > 0 and pi * distance_yz >= rho:
            return x + (1 + pi/distance_yz) * (z - y)
        else:
            return y + (distance_yz / rho) * (pi * (x - y) + distance_xy * (z - y))
    
    def project_on_lp_ball(self, x, num_iters=1000):
        #define g and its gradient
        g = lambda x: (np.linalg.norm(x, self.p) ** self.p) - 1
        grad_g = lambda x: self.p * np.sign(x) * np.power(x, self.p-1)
        x_t = x

        #iterative projection
        g_x = g(x_t)
        count = 0
        while g_x > 0 and count < num_iters:
            count += 1
            #project onto halfplane
            grad_x_t = grad_g(x_t)
            z_t = x_t - g_x * grad_x_t / np.dot(grad_g(x_t), grad_x_t)
            x_t = self.projection_operator(x, x_t, z_t)
        return x_t
    
    def projection(self, x):
        if np.linalg.norm(x, self.p) <= self.r:
            return x
        
        #projection on l1-ball
        if self.p == 1:
            x_hat = np.sign(x) * self.project_on_simplex(x, 1)
        elif self.p == 2:
            x_hat = x / np.linalg.norm(x, 2)
        elif self.p == np.inf:
            x_hat = np.sign(x) * np.min(np.vstack([np.abs(x), np.ones_like(x)]), axis=0)
        else:
            x_hat = self.project_on_lp_ball(x)
        
        return x_hat * self.r
    
    def projected_gradient_descent(self, f_opt, s=0.1, max_iter=1000, epsilon=1e-5):
        #s= first step size
        errors = []
        x_k = self.x0
        for i in range(max_iter):
            g_k = self.grad_f(x_k)
            x_hat = self.projection(x_k - s*g_k)

            #check if convergence close enough
            proj_gap = np.linalg.norm(x_hat - x_k, 2)
            if proj_gap < epsilon:
                break

            #step size
            alpha_k = self.armijo_linesearch(x_k, x_hat - x_k, g_k)

            x_k += alpha_k * (x_hat - x_k)

            #plotting the error
            if f_opt is not None:
                errors.append(self.f(x_k) - f_opt)
            else:
                errors.append(proj_gap)
        
        return x_k, errors