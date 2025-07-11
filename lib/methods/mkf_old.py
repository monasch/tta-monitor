import numpy as np
from scipy.stats import multivariate_normal
import matplotlib.pyplot as plt
import pdb
import torch
from torch.distributions import MultivariateNormal
import torch.distributions as dist
from sklearn.cluster import KMeans
import numpy as np
import matplotlib.pyplot as plt
import math
import random
import torch.nn as nn
from lib.linalg import create_identity, initialize_covariance, ensure_symmetry, inverse_with_cholesky, is_pos_sd



class MixtureKalmanFilters(nn.Module):
    def __init__(self, K, D, mode=None, T=1, s=np.inf, dtype=torch.float64, x=None, init='kmeans', mean_init_value=None, tol=1e-4, mean_init_online='last_post', seed=1) -> None:
        super().__init__()

        self.K = K 
        self.D = D
        self.mode = mode
        self.s = s
        self.dtype = dtype
        self.T = T
        self.current_t = None
        self.tol = tol
        self.mean_init_online = mean_init_online
        self.mean_init_value = mean_init_value
        self.seed = seed

        np.random.seed(seed)
        random.seed(seed)
        torch.manual_seed(seed)

        self.initialize_parameters(x=x, init=init, mean_init=mean_init_value)
        self.history = {}
        #pdb.set_trace()


    def initialize_parameters(self, x=None, init='kmeans', mean_init=None):
        I = create_identity(self.D, self.D)
        self.A = 1 * create_identity(self.K, self.D, self.D) #+ 0.01 * torch.randn(self.K, self.D, self.D)      deterministic Identity   
        self.pi = torch.ones(self.T, self.K) / self.K
        self.sigma_trans = 0.01 * I #* initialize_covariance(self.D, self.D) # deterministic
        self.sigma_obs = 0.5 * I # * initialize_covariance(self.D, self.D)  # deterministic, higher noise
        self.sigma_0 = 10 * create_identity(self.K, self.D, self.D) #initialize_covariance(self.K, self.D, self.D)
        #pdb.set_trace()

        if init == 'kmeans':
            kmeans = KMeans(self.K).fit(x[:,0,:,0])
            centers = torch.from_numpy(kmeans.cluster_centers_)
            self.mu_0 = centers.unsqueeze(-1)
            self.post_means = centers.unsqueeze(0).repeat(self.T, 1, 1).unsqueeze(-1)

        elif init == 'random_obs': 
            assert x is not None, "provide data x"
            N, T, D, _ = x.shape
            random_indices = torch.randperm(N)[:self.K]
            self.mu_0 = x[random_indices, 0]
            random_indices = torch.stack([torch.randperm(N)[:self.K] for _ in range(T)])
            self.post_means = x[random_indices.T, torch.arange(T), :, :].transpose(0, 1)
        
        elif init == 'custom':
            assert mean_init is not None, "provide initial mean"
            self.mu_0 = mean_init.unsqueeze(-1)
            self.post_means = mean_init.unsqueeze(0).repeat(self.T, 1, 1).unsqueeze(-1)

        self.sigma_obs = self.sigma_obs.to(dtype=self.dtype)
        self.sigma_trans = self.sigma_trans.to(dtype=self.dtype)
        self.A = self.A.to(dtype=self.dtype)
        self.mu_0 = self.mu_0.to(dtype=self.dtype)
        self.sigma_0 = self.sigma_0.to(dtype=self.dtype)
        self.pi = self.pi.to(dtype=self.dtype)
        self.post_means = self.post_means.to(dtype=self.dtype)
    
    def load_mean_init(self):
        #if self.current_t ==5: pdb.set_trace()

        # load random init in the very first time step
        if self.current_t == 0:
            mean_init = self.post_means[:self.current_t+1]

        # set last infered mean as starting point
        elif self.current_t > 0:
            start = max(0, len(self.post_means) - (self.s - 1) )

            if self.mean_init_online == 'last_post':
                init_value = self.post_means[-1:]
            elif self.mean_init_online == 'custom':
                init_value = self.mean_init_value.unsqueeze(-1).unsqueeze(0)
            elif self.mean_init_online == 'prior':
                init_value = self.prior_means[-1:]

            mean_init = torch.cat([self.post_means[start:], init_value], dim=0)

        return mean_init


    def em_algo_online(self, x, mask, max_iter_t0=200, max_iter=10, logger=None, wandb=None):

        ll_old = 0
        ll_list = []

        # global initialization
        sigma_obs = self.sigma_obs  
        sigma_trans = self.sigma_trans
        A = self.A
        mu_0 = self.mu_0
        sigma_0 = self.sigma_0
        pi = self.pi
        et_1_T = self.post_means

        for t in range(self.T):

            if logger: 
                logger.info("--------- Time {t} ---------")
            else:
                print(f"--- time {t} ---")

            
            # initialize at time t 
            self.current_t = t
            self.start_t = max(0, self.current_t - self.s + 1)
            #pdb.set_trace()


            x_t = x[:, self.start_t:self.current_t+1]
            mask_t = mask[:, self.start_t:self.current_t+1]
            pi_t = self.pi[self.start_t:self.current_t+1]
            et_1_T = self.load_mean_init()

            max_iterations = max_iter_t0 if t == 0 else max_iter

            for iteration in range(max_iterations):

                c_t, et_1_T, ett_2_T, ett_1_T, et1t1_2_T, ett1_2_T, prior_means, prior_covs = self.e_step(x_t, mask_t, sigma_obs, sigma_trans, A, mu_0, sigma_0, pi_t, et_1_T)
                pi_t, A, sigma_trans, sigma_obs, mu_0, sigma_0 = self.m_step(x_t, mask_t, c_t, et_1_T, ett_1_T, ett_2_T, ett1_2_T, et1t1_2_T)
                
                estimates = {
                        "c": c_t, 
                        "post_means": et_1_T, 
                        "ett_2_T": ett_2_T, 
                        "ett_1_T": ett_1_T, 
                        "et1t1_2_T": et1t1_2_T, 
                        "ett1_2_T": ett1_2_T,
                        "pi": pi_t, 
                        "A": A, 
                        "sigma_trans": sigma_trans, 
                        "sigma_obs": sigma_obs,
                        "mu_0": mu_0,
                        "sigma_0": sigma_0,
                        "prior_means": prior_means[:-1],
                        "prior_covs": prior_covs[:-1],
                        "iteration": iteration,
                        "x": x_t,
                        "mask": mask_t
                        } 

                ll_new = self.incomp_log_likelihood(estimates)
                ll_list.append(ll_new)

                if logger: 
                    logger.info(f'Log-likelihood iter {iteration}: {ll_new}')
                else:
                    print(f'Log-likelihood iter {iteration}: {ll_new}')
                if wandb:
                    wandb.log({
                                'log-likelihood': ll_new
                            })

                if np.abs(ll_new - ll_old) < self.tol:
                    break
                ll_old = ll_new
            
            estimates["log_likelihood"] = torch.tensor(ll_list)
            
            # end of time step t
            self.sigma_obs = sigma_obs 
            self.sigma_trans = sigma_trans 
            self.A = A 
            self.mu_0 = mu_0 
            self.sigma_0 = sigma_0 
            self.pi[self.start_t:self.current_t+1] = pi_t 
            self.post_means = et_1_T 
            self.prior_means = prior_means
            self.estimates = estimates
            self.history[self.current_t] = estimates




    def em_algo(self, x, mask, max_iter=100, logger=None, wandb=None):

        ll_old = 0
        ll_list = []

        sigma_obs = self.sigma_obs  
        sigma_trans = self.sigma_trans
        A = self.A
        mu_0 = self.mu_0
        sigma_0 = self.sigma_0
        pi = self.pi
        et_1_T = self.post_means

        for iteration in range(max_iter):

            c, et_1_T, ett_2_T, ett_1_T, et1t1_2_T, ett1_2_T, prior_means, prior_covs = self.e_step(x, mask, sigma_obs, sigma_trans, A, mu_0, sigma_0, pi, et_1_T)
            pi, A, sigma_trans, sigma_obs, mu_0, sigma_0 = self.m_step(x, mask, c, et_1_T, ett_1_T, ett_2_T, ett1_2_T, et1t1_2_T)
            
            estimates = {
                    "c": c, 
                    "post_means": et_1_T, 
                    "ett_2_T": ett_2_T, 
                    "ett_1_T": ett_1_T, 
                    "et1t1_2_T": et1t1_2_T, 
                    "ett1_2_T": ett1_2_T,
                    "pi": pi, 
                    "A": A, 
                    "sigma_trans": sigma_trans, 
                    "sigma_obs": sigma_obs,
                    "mu_0": mu_0,
                    "sigma_0": sigma_0,
                    "prior_means": prior_means[:-1],
                    "prior_covs": prior_covs[:-1],
                    "iteration": iteration,
                    "x": x,
                    "mask": mask,
                    } 

            ll_new = self.incomp_log_likelihood(estimates)
            ll_list.append(ll_new)

            if logger: 
                logger.info(f'Log-likelihood iter {iteration}: {ll_new}')
            else:
                print(f'Log-likelihood iter {iteration}: {ll_new}')
            if wandb:
                wandb.log({
                            'log-likelihood': ll_new
                        })

            if np.abs(ll_new - ll_old) < self.tol:
                break
            ll_old = ll_new
        
        estimates["log_likelihood"] = torch.tensor(ll_list)

        self.sigma_obs = sigma_obs 
        self.sigma_trans = sigma_trans 
        self.A = A 
        self.mu_0 = mu_0 
        self.sigma_0 = sigma_0 
        self.pi = pi 
        self.post_means = et_1_T 
        self.estimates = estimates



    def e_step(self, x, mask, sigma_obs, sigma_trans, A, mu_0, sigma_0, pi, m):

        c = self.posterior_c(x=x, mask=mask, m=m, sigma_obs=sigma_obs, pi=pi)
        
        post_means, post_covs, prior_means, prior_covs = self.forward_recursion(x=x, 
                                                            mask=mask,
                                                            sigma_obs=sigma_obs, 
                                                            sigma_trans=sigma_trans, 
                                                            A=A, 
                                                            mu_0=mu_0, 
                                                            sigma_0=sigma_0, 
                                                            c=c)
        smoothed_post_means, smoothed_post_covs, Js = self.backward_recursion(post_means=post_means, 
                                                            post_covs=post_covs, 
                                                            prior_means=prior_means,
                                                            prior_covs=prior_covs, 
                                                            A=A)
        et_1_T, ett_2_T, ett_1_T, et1t1_2_T, ett1_2_T = self.posterior_marginals_m(smoothed_post_means=smoothed_post_means, 
                                                            smoothed_post_covs=smoothed_post_covs, 
                                                            Js=Js)

        return c, et_1_T, ett_2_T, ett_1_T, et1t1_2_T, ett1_2_T, prior_means, prior_covs


    def m_step(self, x, mask, c, et_1_T, ett_1_T, ett_2_T, ett1_2_T, et1t1_2_T):
        
        pi = self.maximize_pi(post_c=c)
        #A = self.maximize_A(ett1_2_T=ett1_2_T, et1t1_2_T=et1t1_2_T)
        #sigma_trans = self.maximize_sigma_trans(ett_2_T=ett_2_T, ett1_2_T=ett1_2_T, et1t1_2_T=et1t1_2_T, A=A)
        sigma_obs = self.maximize_sigma_obs(c, x, mask, et_1_T=et_1_T, ett_1_T=ett_1_T)
        mu_0 = self.maximize_mu_0(et_1_T=et_1_T)
        sigma_0 = self.maximize_sigma_0(et_1_T=et_1_T, ett_1_T=ett_1_T)

        if self.current_t == 0:  
            A = self.A
            sigma_trans = self.sigma_trans

        else: 
            A = self.maximize_A(ett1_2_T=ett1_2_T, et1t1_2_T=et1t1_2_T)
            sigma_trans = self.maximize_sigma_trans(ett_2_T=ett_2_T, ett1_2_T=ett1_2_T, et1t1_2_T=et1t1_2_T, A=A)
        

        return pi, A, sigma_trans, sigma_obs, mu_0, sigma_0


    ########## E-STEP ###########

    def posterior_c(self, x, mask, m, sigma_obs, pi):
        N, T, D, _ = x.shape
        T, K = pi.shape
        D, D = sigma_obs.shape

        # Ensure inputs are of correct dtype
        x = x.to(self.dtype)
        m = m.to(self.dtype)
        sigma_obs = sigma_obs.to(self.dtype)
        pi = pi.to(self.dtype)

        log_pi = torch.log(pi)

        c = torch.zeros(N, T, K, dtype=self.dtype)
        mask = mask[:, :, 0, :]     # N, T, 1  - this assumes that there are no partially observed inputs (which makes sense given we operate in feature space)

        #if self.current_t == 5: pdb.set_trace()

        for k in range(self.K):
            for t in range(T):

                mvn = MultivariateNormal(m[t, k, :, 0], covariance_matrix=sigma_obs)
                # Compute log probability of each sample
                log_prob = mvn.log_prob(x[:, t, :, 0])
                # Multiply by the prior probability (pi) and convert to actual probabilities
                c[:, t, k] = log_prob + log_pi[t, k]

        # Normalize across the K dimension
        log_prob_norm = torch.logsumexp(c, dim=-1, keepdim=True)
        c = torch.exp(c - log_prob_norm)
        

        # Assertion to check if the sum across clusters for each sample is 1
        assert torch.all(torch.isclose(c.sum(dim=-1), torch.ones_like(c.sum(dim=-1)))), f"Sum across clusters is not 1 but {c.sum(dim=-1).mean()}"

        c = mask * c

        return c

    def forward_recursion(self, x, mask, sigma_obs, sigma_trans, A, mu_0, sigma_0, c):
        #import pdb; pdb.set_trace()

        N, T, D, _ = x.shape

        prior_mean = mu_0
        prior_cov = sigma_0

        post_mean_list = []
        post_cov_list = []
        
        prior_mean_list = [prior_mean]
        prior_cov_list = [prior_cov]

        for t in range(T):
            x_t = x[:,t,:,:] 
            mask_t = mask[:,t,:,:] 
            c_t = c[:,t,:]

            # posterior at time t
            local_post_mean, local_post_cov = self.local_update_step(x_t, mask_t, prior_mean, prior_cov, sigma_obs, c_t)
            global_post_mean, global_post_cov = self.global_update_step(local_post_mean, local_post_cov, c_t)

            # prior for time t+1
            prior_mean, prior_cov = self.predict_step(global_post_mean, global_post_cov, A, sigma_trans)

            post_mean_list.append(global_post_mean)
            post_cov_list.append(global_post_cov)
            prior_mean_list.append(prior_mean)
            prior_cov_list.append(prior_cov)

        post_means = torch.stack(post_mean_list, dim=0)     # T, K, D, 1
        post_covs = torch.stack(post_cov_list, dim=0)
        prior_means = torch.stack(prior_mean_list, dim=0)#[:-1]     # T, K, D, 1
        prior_covs = torch.stack(prior_cov_list, dim=0)#[:-1]

        return post_means, post_covs, prior_means, prior_covs



    def backward_recursion(self, post_means, post_covs, prior_means, prior_covs, A):
        T, K, D, D = prior_covs.shape
        T, K, D, _ = post_means.shape
        assert is_pos_sd(post_covs), "post_covs not postive semi-definite in backward_recursion"

        smoothed_post_mean = post_means[-1, :, :, :]
        smoothed_post_cov = post_covs[-1, :, :, :]

        prior_covs_inv = inverse_with_cholesky(prior_covs)
        assert is_pos_sd(prior_covs_inv), "prior_cov_inv not postive semi-definite in backward_recursion"
        J_T = torch.matmul(post_covs[-1, :, :, :], torch.matmul(torch.transpose(A, -1, -2), prior_covs_inv[-1,:,:,:]))

        smoothed_post_mean_list = [smoothed_post_mean]
        smoothed_post_cov_list = [smoothed_post_cov]
        J_list = [J_T]
        for t in range(2, T+1):
            post_mean = post_means[-t,:,:,:]
            prior_mean = prior_means[-t,:,:,:]      # from t=1,...,T+1
            post_cov = post_covs[-t,:,:,:]
            prior_cov_inv = prior_covs_inv[-t,:,:,:]
            prior_cov = prior_covs[-t,:,:,:]

            #pdb.set_trace()
            J = torch.matmul(post_cov, torch.matmul(torch.transpose(A, -1, -2), prior_cov_inv))  # K, D, D

            smoothed_post_mean = post_mean + torch.matmul(J, (smoothed_post_mean - prior_mean))
            #assert is_pos_sd(prior_cov), "prior_cov not postive semi-definite in backward_recursion"
            #assert is_pos_sd(smoothed_post_cov), "smoothed_post_cov not postive semi-definite in backward_recursion"
            smoothed_post_cov_prior_cov = ensure_symmetry(smoothed_post_cov - prior_cov)
            #assert is_pos_sd(smoothed_post_cov_prior_cov), "smoothed_post_cov_prior_cov not postive semi-definite in backward_recursion"
            
            smoothed_post_cov = post_cov + torch.matmul(torch.matmul(J, (smoothed_post_cov_prior_cov)), torch.transpose(J, -1, -2))
            smoothed_post_cov = ensure_symmetry(smoothed_post_cov)

            smoothed_post_mean_list.append(smoothed_post_mean)
            smoothed_post_cov_list.append(smoothed_post_cov)
            J_list.append(J)
        #pdb.set_trace()

        #assert is_pos_sd(smoothed_post_cov), "smoothed_post_cov not postive semi-definite in backward_recursion"

        smoothed_post_means = torch.flip(torch.stack(smoothed_post_mean_list, dim=0), dims=[0])
        smoothed_post_covs = torch.flip(torch.stack(smoothed_post_cov_list, dim=0), dims=[0])
        Js = torch.flip(torch.stack(J_list, dim=0), dims=[0])
        
        return smoothed_post_means, smoothed_post_covs, Js


    def posterior_marginals_m(self, smoothed_post_means, smoothed_post_covs, Js):
        Js_1 = Js[:-1,:,:,:] 
        assert is_pos_sd(smoothed_post_covs), "smoothed_post_covs not postive semi-definite in posterior_marginals_m"

        et_1_T = smoothed_post_means
        ett_1_T = smoothed_post_covs + torch.matmul(smoothed_post_means, torch.transpose(smoothed_post_means, -1, -2))

        if self.current_t == 0: 
            et1t1_2_T = None
            ett1_2_T = None
            ett_2_T = None
        else:
            ett1_2_T = torch.matmul(smoothed_post_covs[1:], torch.transpose(Js_1, -1, -2)) + torch.matmul(smoothed_post_means[1:], torch.transpose(smoothed_post_means[:-1], -1, -2))
            et1t1_2_T = ett_1_T[:-1]
            ett_2_T = ett_1_T[1:]
            #assert is_pos_sd(ett_1_T), "ett_1_T not postive semi-definite in posterior_marginals_m"

        return et_1_T, ett_2_T, ett_1_T, et1t1_2_T, ett1_2_T


    def global_update_step(self, local_post_mean, local_post_cov, c):
        N, K = c.shape     # index t
        #pdb.set_trace()
        N, K, D, _ = local_post_mean.shape

        alpha = c / c.sum(dim=0, keepdim=True)      # N, K
        alpha = alpha.unsqueeze(-1).unsqueeze(-1)   # N, K, 1, 1 

        global_post_mean = (alpha * local_post_mean).sum(dim=0)     # K, D, 1
        loc_glob = local_post_mean - global_post_mean.unsqueeze(0)  # N, K, D, 1
        global_post_cov = (alpha * (local_post_cov + torch.matmul(loc_glob, torch.transpose(loc_glob, -1, -2)))).sum(dim=0)
        global_post_cov = ensure_symmetry(global_post_cov)

        return global_post_mean, global_post_cov


    def predict_step(self, post_mean, post_cov, A, sigma_trans):
        K, D, _ = post_mean.shape      # index t
        K, D, D = post_cov.shape    # index t
        D, D = sigma_trans.shape

        sigma_trans = sigma_trans.unsqueeze(0)  # 1, D, D
        assert is_pos_sd(sigma_trans), "sigma_trans not postive semi-definite in predict_step"
        assert is_pos_sd(post_cov), "post_cov not postive semi-definite in predict_step"

        next_prior_mean = torch.matmul(A, post_mean)
        next_prior_cov = sigma_trans + torch.matmul(A, torch.matmul(post_cov, torch.transpose(A, -1, -2)))
        next_prior_cov = ensure_symmetry(next_prior_cov)
        assert is_pos_sd(next_prior_cov), "next_prior_cov not postive semi-definite in predict_step"

        return next_prior_mean, next_prior_cov


    def local_update_step(self, x, mask, prior_mean, prior_cov, sigma_obs, c):
        #pdb.set_trace()
        K, D, _ = prior_mean.shape  # index t 
        K, D, D = prior_cov.shape   # index t
        N, K = c.shape              # index t
        N, D, _ = x.shape              # index t
        D, D = sigma_obs.shape
        
        sigma_obs = sigma_obs.unsqueeze(0).unsqueeze(0) # 1, 1, D, D
        prior_cov = prior_cov.unsqueeze(0)              # 1, K, D, D
        prior_mean = prior_mean.unsqueeze(0)            # 1, K, D, 1
        c = c.unsqueeze(-1).unsqueeze(-1)               # N, K, 1, 1
        x = x.unsqueeze(1)    
        mask = mask.unsqueeze(1)    
                                
        assert is_pos_sd(sigma_obs), "sigma_obs not postive semi-definite in local_update_step"
        assert is_pos_sd(prior_cov), "prior_cov not postive semi-definite in local_update_step"
        c_obs = c * inverse_with_cholesky(sigma_obs)         # should be masked already
        inv_prior_cov = inverse_with_cholesky(prior_cov)

        inv_prior_obs = inv_prior_cov + c_obs
        inv_prior_obs = ensure_symmetry(inv_prior_obs)
        assert is_pos_sd(inv_prior_obs), "inv_prior_obs not postive semi-definite in local_update_step"
        local_post_cov = inverse_with_cholesky(inv_prior_obs) 

        local_post_mean = torch.matmul(local_post_cov, (torch.matmul(inv_prior_cov, prior_mean) + torch.matmul(c_obs, mask * x)))
        local_post_cov = ensure_symmetry(local_post_cov)

        return local_post_mean, local_post_cov


    ########## M-STEP ###########

    def maximize_pi(self, post_c):
        pi = post_c.mean(axis=0) 
        return pi


    def maximize_A(self, ett1_2_T, et1t1_2_T):
        t_1, K, D, D = ett1_2_T.shape
        t_1, K, D, D = et1t1_2_T.shape
        ett1_2_T_sum = ett1_2_T.sum(dim=0)
        
        assert is_pos_sd(et1t1_2_T.sum(dim=0)), "not postive semi-definite in maximize_A"
        et1t1_2_T_inv_sum = inverse_with_cholesky(et1t1_2_T.sum(dim=0))
        A = torch.matmul(ett1_2_T_sum, et1t1_2_T_inv_sum)

        return A



    def maximize_sigma_trans(self, ett_2_T, ett1_2_T, et1t1_2_T, A):
        t_1, K, D, D = ett_2_T.shape
        summands1 = ett_2_T - torch.matmul(ett1_2_T, torch.transpose(A, -1, -2))
        summands2 = - torch.matmul(A, torch.transpose(ett1_2_T, -1, -2)) + torch.matmul(torch.matmul(A, et1t1_2_T), torch.transpose(A, -1, -2))
        sigma_trans = torch.sum(summands1 + summands2, dim=[0,1]) / ((t_1)*K)
        sigma_trans = ensure_symmetry(sigma_trans)
        return sigma_trans



    def maximize_sigma_obs(self, c, x, mask, et_1_T, ett_1_T):
        T, K, D, _ = et_1_T.shape
        T, K, D, D = ett_1_T.shape
        N, T, K = c.shape
        N, T, D, _ = x.shape

        ett_1_T = ett_1_T.unsqueeze(0)              # 1, T, K, D, D 
        et_1_T = et_1_T.unsqueeze(0)                # 1, T, K, D, 1 
        x = x.unsqueeze(2)                  # N, T, 1, D, 1
        mask = mask.unsqueeze(2)                  # N, T, 1, D, 1
        c = c.unsqueeze(-1).unsqueeze(-1)   # N, T, K, 1, 1
        x = mask * x

        nom = c * (torch.matmul(x, x.transpose(-1, -2)) - torch.matmul(et_1_T, torch.transpose(x, -1, -2)) - torch.matmul(x, torch.transpose(et_1_T, -1, -2)) + ett_1_T)
        sigma_obs = nom.sum(dim=[0,1,2]) / c.sum()
        sigma_obs = ensure_symmetry(sigma_obs)
        return sigma_obs



    def maximize_mu_0(self, et_1_T):
        return et_1_T[0]


    def maximize_sigma_0(self, et_1_T, ett_1_T):
        #assert is_pos_sd(ett_1_T), "ett_1_T not postive semi-definite in maximize_sigma_0"

        sigma_0 = ett_1_T[0] - torch.matmul(et_1_T[0], torch.transpose(et_1_T[0], -1, -2))
        sigma_0 = ensure_symmetry(sigma_0)
        assert is_pos_sd(sigma_0), "sigma_0 not postive semi-definite in maximize_sigma_0"
        return sigma_0


    def incomp_log_likelihood(self, estimates):
        x = estimates["x"]
        N, T, D, _ = x.shape

        sigma_obs = estimates["sigma_obs"].unsqueeze(0).unsqueeze(0)      # 1, 1, D, D
        pi = estimates["pi"].unsqueeze(0)                                 # 1, T, K 
        prior_means = estimates["prior_means"]                            # T, K, D, 1 
        prior_covs = estimates["prior_covs"]                              # T, K, D, D 
        x = x.unsqueeze(2)                                                # N, T, 1, D, 1
        mask = estimates["mask"][:, :, 0, 0]                              # N, T

        #assigned_class = torch.argmax(estimates["c"], dim=-1)
        #time_indices = torch.arange(T).unsqueeze(0).expand(N, -1)
        #selected_means = estimates["prior_means"][time_indices, assigned_class, :, :]
        #selected_covs = estimates["prior_covs"][time_indices, assigned_class, :, :]
        #pdb.set_trace()

        ssm = dist.MultivariateNormal(loc=prior_means.squeeze(-1), 
                                            covariance_matrix=prior_covs + sigma_obs) 

        # sum over k
        lik_mix = torch.sum(pi * torch.exp(ssm.log_prob(x.squeeze(-1))), dim=-1)
        ll = torch.sum(mask * torch.log(lik_mix))

        return ll






