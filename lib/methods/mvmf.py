import torch 
import torch.nn as nn
import numpy as np
import os
import random
import pdb

from lib import linalg
from lib import distributions

class vmf_vi:
    def __init__(self,
                    K, 
                    D, 
                    mode=None, 
                    s=np.inf, 
                    dtype=torch.float64, 
                    mean_init_value=None, 
                    mean_init_mode='last_mean', 
                    tol=1e-4, 
                    seed=1, 
                    class_specific_kappa_obs=False,
                    class_specific_kappa_trans=False,
                    compute_log_partition=False,
                    learn_mu_0=True,
                    learn_kappa_trans=True,
                    learn_kappa_obs=True,
                    learn_kappa_0=True,
                    learn_pi=True,
                    trans_noise_init=1000,
                    obs_noise_init=100,
                    prediction_mode='post_mean',
                    history_tracking=False,
                    reset_kappa_obs=False,
                    reset_kappa_trans=False,
                    ) -> None:
        
        self.K = K 
        self.D = D
        self.mode = mode
        self.s = s
        self.dtype = dtype
        self.dtype_min = torch.float32 if self.dtype == torch.float16 else self.dtype
        self.mean_init_mode = mean_init_mode
        self.mean_init_value = mean_init_value
        self.tol = tol
        self.seed = seed
        self.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        self.current_t = None
        self.class_specific_kappa_obs = class_specific_kappa_obs
        self.class_specific_kappa_trans = class_specific_kappa_trans
        self.compute_log_partition = compute_log_partition
        self.learn_mu_0 = learn_mu_0
        self.learn_kappa_trans = learn_kappa_trans
        self.learn_kappa_obs = learn_kappa_obs
        self.learn_kappa_0 = learn_kappa_0
        self.learn_pi = learn_pi
        self.trans_noise_init = trans_noise_init
        self.obs_noise_init = obs_noise_init
        self.prediction_mode = prediction_mode
        self.reset_kappa_obs = reset_kappa_obs
        self.reset_kappa_trans = reset_kappa_trans
        self.history_tracking = history_tracking
        self.history = {}
        
        np.random.seed(seed)
        random.seed(seed)
        torch.manual_seed(seed)

        self.initialize_parameters()
        #self.history = {}

    def initialize_parameters(self):
        #I = linalg.create_identity(self.D, self.D)
        #self.A = 1 * linalg.create_identity(self.K, self.D, self.D) 
        self.pi = torch.ones(1, self.K) / self.K
        self.kappa_0 = 100 * torch.ones(self.K)
        assert self.mean_init_value is not None, "provide initial mean"
        self.mu_0 = self.mean_init_value.unsqueeze(-1)
        self.means = self.mean_init_value.unsqueeze(0).unsqueeze(-1)
        self.kappa_trans = self.trans_noise_init * torch.ones(self.K)
        self.kappa_obs = self.obs_noise_init * torch.ones(self.K)

        self.kappa_obs = self.kappa_obs.to(dtype=self.dtype, device=self.device)
        self.kappa_trans = self.kappa_trans.to(dtype=self.dtype, device=self.device)
        #self.A = self.A.to(dtype=self.dtype, device=self.device)
        self.mu_0 = self.mu_0.to(dtype=self.dtype, device=self.device)
        self.kappa_0 = self.kappa_0.to(dtype=self.dtype, device=self.device)
        self.pi = self.pi.to(dtype=self.dtype, device=self.device)
        self.means = self.means.to(dtype=self.dtype, device=self.device)
        self.current_t = 0
    

    def load_E_m_init(self):

        # load random init in the very first time step
        if self.current_t == 0:
            mean_init = self.means #[:self.current_t+1]

        # set last infered mean as starting point
        elif self.current_t > 0:
            start = max(0, len(self.means) - (self.s - 1) )

            if self.mean_init_mode == 'last_mean':
                init_value = self.E_m[-1:]
            elif self.mean_init_mode == 'source_weights':
                init_value = self.mean_init_value.unsqueeze(-1).unsqueeze(0)

            mean_init = torch.cat([self.means[start:], init_value], dim=0)

        return mean_init


    def load_pi_init(self):

        if self.current_t == 0:
            pi_init = self.pi       # (1, K)

        elif self.current_t > 0:
            start = max(0, len(self.pi) - (self.s - 1) )
            init_value = torch.ones(1, self.K, device=self.device) / self.K
            pi_init = torch.cat([self.pi[start:], init_value], dim=0)

        return pi_init

    def load_kappa_obs_init(self):

        if self.reset_kappa_obs:
            kappa_obs = self.obs_noise_init * torch.ones(self.K)
        else:
            kappa_obs = self.kappa_obs

        return kappa_obs.to(self.device)

    def load_kappa_trans_init(self):

        if self.reset_kappa_trans:
            kappa_trans = self.trans_noise_init * torch.ones(self.K)
        else:
            kappa_trans = self.kappa_trans

        return kappa_trans.to(self.device)


    def em_algo_online_timestep(self, x, mask, max_iter_t0=1, max_iter=1, logger=None, wandb=None):
        x = x.to(dtype=self.dtype, device=self.device)
        mask = mask.to(device=self.device)

        ll_old = 0
        ll_list = []
        
        self.pi_t = self.load_pi_init().clone()
        self.E_m = self.load_E_m_init().clone()
        self.kappa_obs = self.load_kappa_obs_init().clone()
        self.kappa_trans = self.load_kappa_trans_init().clone()

        max_iterations = max_iter_t0 if self.current_t == 0 else max_iter
        for iteration in range(max_iterations):
            print(f'iteration: {iteration}')

            self.e_step(x, mask, self.E_m, self.pi_t, self.kappa_obs, self.kappa_trans, self.mu_0, self.kappa_0)
            self.m_step(x, mask, self.E_m, self.E_c)
            if self.prediction_mode == 'cluster_assignment_post':
                #print('one more variational c step')
                self.E_c = self.variational_c(x, mask, self.E_m, self.kappa_obs, self.pi_t)
            #pdb.set_trace()

            self.pi = self.pi_t.clone() 
            self.means = self.E_m.clone() 

            #ll_new = self.incomp_log_likelihood(x, mask)
            #ll_list.append(ll_new)

            #if logger: 
            #    logger.info(f'Log-likelihood iter {iteration}: {ll_new}')
            #else:
            #    print(f'Log-likelihood iter {iteration}: {ll_new}')
            #if wandb:
            #    wandb.log({
            #                'log-likelihood': ll_new
            #            })

            #if np.abs(ll_new.cpu().item() - ll_old) < self.tol:
            #    break
            #ll_old = ll_new
        if self.history_tracking: 
            self.history[self.current_t] = {'E_c': self.E_c,
                                            'psi': self.psi,
                                            'gamma': self.gamma,
                                            'E_m': self.E_m,
                                            'x': x,
                                            'mask': mask, 
                                            'pi': self.pi, 
                                            'kappa_obs': self.kappa_obs,
                                            'kappa_trans': self.kappa_trans,
                                            'kappa_0': self.kappa_0,
                                            'mu_0': self.mu_0
                                            }
        
        self.current_t += 1

    def e_step(self, x, mask, E_m, pi, kappa_obs, kappa_trans, mu_0, kappa_0):
        self.E_c = self.variational_c(x, mask, E_m, kappa_obs, pi)
        self.E_m, self.psi, self.gamma = self.variational_m(x, mask, self.E_c, E_m, kappa_trans, kappa_obs, mu_0, kappa_0)


    def m_step(self, x, mask, E_m, E_c):
        if self.learn_pi:
            self.pi_t = self.maximize_pi(E_c, mask)
        if self.learn_mu_0:
            self.mu_0 = self.maximize_mu_0(E_m)
        if self.learn_kappa_0:
            self.kappa_0 = self.maximize_kappa_0(E_m)
        if self.learn_kappa_obs:
            self.kappa_obs = self.maximize_kappa_obs(x, mask, E_m, E_c)
        if self.current_t > 0 and self.learn_kappa_trans:  
            self.kappa_trans = self.maximize_kappa_trans(E_m)



    def variational_c(self, x, mask, E_m, kappa_obs, pi, batched=False):
        N, T, D, _ = x.shape
        T, K = pi.shape

        # Ensure inputs are of correct dtype
        x = x.to(dtype=self.dtype_min, device=self.device)
        mask = mask.to(device=self.device)
        E_m = E_m.to(dtype=self.dtype_min, device=self.device)
        #kappa_obs = kappa_obs.to(dtype=self.dtype_min, device=self.device)
        pi = pi.to(dtype=self.dtype_min, device=self.device)

        log_pi = torch.log(pi)

        if batched: 
            # get variational parameter lambda; q(c; lam)
            log_rho = torch.zeros(N, T, K, device=self.device, dtype=self.dtype_min)
            mask = mask[:, :, 0, :]     # N, T, 1  - this assumes that there are no partially observed inputs (which makes sense given we operate in feature space)
            
            x_flat = x[:, :, :, 0]  # [N, T, D]
            mu = E_m[:, :, :, 0]    # [T, K, D]

            # Step 2: Compute log vMF probabilities in batch
            log_probs = distributions.vmf_log_prob_batched(x_flat, mu, kappa_obs, compute_log_partition=self.compute_log_partition)  # [N, T, K]

            # Step 3: Add log pi and normalize
            log_rho = log_probs + torch.log(pi)  # log_pi shape: [T, K], broadcastable
            log_rho_norm = torch.logsumexp(log_rho, dim=-1, keepdim=True)
            lam = torch.exp(log_rho - log_rho_norm)

        else: 
            # get variational parameter lambda; q(c; lam)
            log_rho = torch.zeros(N, T, K).to(dtype=self.dtype_min, device=self.device)
            mask = mask[:, :, 0, :]     # N, T, 1  - this assumes that there are no partially observed inputs (which makes sense given we operate in feature space)
            #pdb.set_trace()
            for k in range(self.K):
                for t in range(T):
                    #kappa_class_obs = kappa_obs[k] if self.class_specific_kappa_obs else kappa_obs
                    vmf = distributions.vMF(x_dim=D, mu=E_m[t, k, :, 0], kappa=kappa_obs[k], device=self.device)
                    log_prob = vmf(x[:, t, :, 0], compute_log_partition=self.compute_log_partition) # Don't compute the log partition!! only leads to nummerical inst. 
                    log_rho[:, t, k] = log_prob + log_pi[t, k]  

            # Normalize across the K dimension
            log_rho_norm = torch.logsumexp(log_rho, dim=-1, keepdim=True) 
            lam = torch.exp(log_rho - log_rho_norm)
        
        # Assertion to check if the sum across clusters for each sample is 1
        assert torch.all(torch.isclose(lam.sum(dim=-1), torch.ones_like(lam.sum(dim=-1)), rtol=1e-3)), f"Sum across clusters is not 1 but {lam.sum(dim=-1).mean()}"

        #pdb.set_trace()
        lam = mask * lam
        if lam.isnan().any():
            pdb.set_trace()

        # E_q[c] = lam    -> no need to take further expectations

        return lam.to(dtype=self.dtype)


    def variational_m(self, x, mask, E_c, E_m_old, kappa_trans, kappa_obs, mu_0, kappa_0):
        T, K, D, _ = E_m_old.shape
        N, T, K = E_c.shape
        N, T, D, _ = x.shape

        #pdb.set_trace()

        temp_scaling = None
        if temp_scaling is not None: 
            E_c = torch.softmax(E_c / temp_scaling, dim=-1)


        #A = A.unsqueeze(0).unsqueeze(0)
        #E_m_old = E_m_old.unsqueeze(0)             # 1, T, K, D, 1 
        x = x.unsqueeze(2)                          # N, T, 1, D, 1
        mask = mask.unsqueeze(2)                    # N, T, 1, D, 1
        E_c = E_c.unsqueeze(-1).unsqueeze(-1)       # N, T, K, 1, 1
        x = mask * x  
        kappa_0 = kappa_0.unsqueeze(-1).unsqueeze(-1)                        #    K, 1, 1
        kappa_obs = kappa_obs.unsqueeze(-1).unsqueeze(-1).unsqueeze(0)       # 1, K, 1, 1
        kappa_trans = kappa_trans.unsqueeze(-1).unsqueeze(-1)                # K, 1, 1

        # B observation term t
        # D transition term t+1
        # C transition term t-1

        B = kappa_obs * torch.sum(E_c * x, dim=[0])  # T, K, 1, 1

        # First do forward pass: 
        # use old E_ms for the t+1 terms
        #M = kappa_trans.unsqueeze(0) * torch.matmul(torch.transpose(A, -1, -2), E_m_old)#.squeeze(0)     # T, K, D, 1
        M = kappa_trans.unsqueeze(0) *  E_m_old #.squeeze(0)     # T, K, D, 1
        M = torch.cat([M, torch.zeros_like(M[0]).unsqueeze(0)], dim=0) # mu(t+1): and add zero vector for mu(T+1) # T+1, K, D, 1

        # update the C t-1 terms iteratively
        C_t_minus_1 = kappa_0 * mu_0            # K, D, 1
       
        E_m_forward = []

        for t in range(T):

            psi = C_t_minus_1 + B[t] + M[t+1]           # K, D, 1
            gamma = torch.norm(psi, p=2, dim=-2, keepdim=True)
            psi /= gamma
            gamma = gamma.squeeze(-1).squeeze(-1)       # K
            #pdb.set_trace()
            E_m_t = distributions.expectation_vmf(psi.squeeze(-1), gamma, D).unsqueeze(-1)  # K, D, 1
            E_m_forward.append(E_m_t)
            C_t_minus_1 = kappa_trans * E_m_t   # K, D, 1
            #C_t_minus_1 = kappa_trans * torch.matmul(A, E_m_t)   # K, D, 1
        
        E_m_forward = torch.stack(E_m_forward, dim=0)          # from t=1,...,T
        
        # use the new Expectation of m_t for the C t-1 terms 
        #C = kappa_trans * torch.matmul(A, E_m_forward)      # from t=1,...T
        C = kappa_trans * E_m_forward      # from t=1,...T
        C = torch.cat([kappa_0 * mu_0.unsqueeze(0), C], dim=0)            # add for t=0, ... , T (but T wont be used)  # T+1, K, D, 1

        E_m_t = E_m_forward[-1]                         # mean at last timestep T, mu_T
        E_m_backward = [E_m_t]
        psis = [psi]
        gammas = [gamma]
        # get the t+1 terms iteratively from T -> 1
        #M_t_plus_1 = kappa_trans * torch.matmul(torch.transpose(A, -1, -2), E_m_t)      # K, D, 1
        M_t_plus_1 = kappa_trans * E_m_t     # K, D, 1
        
        # T is already in list, now for T-1 -> 1
        for t in range(T):

            psi = C[-t-2] + B[-t-1] + M_t_plus_1
            gamma = torch.norm(psi, p=2, dim=-2, keepdim=True)
            psi /= gamma
            gamma = gamma.squeeze(-1).squeeze(-1)
            E_m_t = distributions.expectation_vmf(psi.squeeze(-1), gamma, D).unsqueeze(-1)
            E_m_backward.append(E_m_t)
            psis.append(psi)
            gammas.append(gamma)
            #M_t_plus_1 = kappa_trans * torch.matmul(torch.transpose(A, -1, -2), E_m_t)
            M_t_plus_1 = kappa_trans * E_m_t

        E_m_backward = torch.flip(torch.stack(E_m_backward[:-1], dim=0), dims=[0]) # exclude t_0
        psis = torch.flip(torch.stack(psis[:-1], dim=0), dims=[0]) # exclude t_0
        gammas = torch.flip(torch.stack(gammas[:-1], dim=0), dims=[0]) # exclude t_0
        
        return E_m_backward, psis, gammas


    def maximize_pi(self, E_c, mask):
        N, T, D, _ = mask.shape
        N, T, K = E_c.shape

        #pdb.set_trace()
        pi = E_c.sum(axis=0) / mask[:,:,0].sum(axis=0)   # mask: N, T, 1
        norm = torch.sum(pi, dim=1)
        if not torch.isclose(norm, torch.ones_like(norm)).all(): #, f'sum of pi_tk is not 1 but {norm}':
            pdb.set_trace()
        return pi


    def maximize_kappa_trans(self, E_m):
        T, K, D, _ =  E_m.shape
        #pdb.set_trace()
        E_m_lag_1 = E_m[:-1]
        E_m = E_m[1:]
        if self.class_specific_kappa_trans:
            #r = torch.matmul(torch.matmul(torch.transpose(E_m, -1, -2), A), E_m_lag_1).sum(dim=[0]) / (T-1)
            r = torch.matmul(torch.transpose(E_m, -1, -2), E_m_lag_1).sum(dim=[0]) / (T-1)
            r = r.squeeze(-1).squeeze(-1)
        else: 
            #r = torch.matmul(torch.matmul(torch.transpose(E_m, -1, -2), A), E_m_lag_1).sum(dim=[0,1]) / ((T-1)*K)
            r = torch.matmul(torch.transpose(E_m, -1, -2), E_m_lag_1).sum(dim=[0,1]) / ((T-1)*K)
            r = r.squeeze(-1)
        kappa_trans = distributions.get_kappa_from_r(r, D)
        if not self.class_specific_kappa_trans:
            kappa_trans = kappa_trans.repeat(self.K)
        return kappa_trans


    def maximize_kappa_obs(self, x, mask, E_m, E_c):
        T, K, D, _ = E_m.shape
        N, T, K = E_c.shape
        N, T, D, _ = x.shape

        E_m = E_m.unsqueeze(0)                      # 1, T, K, D, 1 
        x = x.unsqueeze(2)                          # N, T, 1, D, 1
        mask = mask.unsqueeze(2)                    # N, T, 1, D, 1
        E_c = E_c.unsqueeze(-1).unsqueeze(-1)       # N, T, K, 1, 1
        x = mask * x
        #pdb.set_trace()
        prod = E_c * torch.matmul(torch.transpose(x, -1, -2), E_m)

        if self.class_specific_kappa_obs:
            # ensure no 0 division
            E_c_sum = E_c.sum(dim=[0,1])
            mask_E_c = E_c_sum == 0.
            mask_E_c = mask_E_c.squeeze(-1).squeeze(-1)

            r = prod.sum(dim=[0,1]) / E_c_sum    # prod.sum() # (K, 1, 1)
            r = r.squeeze(-1).squeeze(-1)
        else:
            r = prod.sum() / (mask[:,:,0,0,0].sum())
        
        if torch.any(r < 0):
            print('r negative')

        kappa_obs = distributions.get_kappa_from_r(torch.abs(r), D)

        # don't change kappa obs for those classes that dont have any observations currently
        if self.class_specific_kappa_obs:
            kappa_obs[mask_E_c] = self.kappa_obs[mask_E_c]
        else: 
            kappa_obs = kappa_obs.repeat(self.K)
        return kappa_obs


    def maximize_kappa_0(self, E_m):
        T, K, D, _ = E_m.shape
        E_m_1 = E_m[0].squeeze(-1)                      # 1, K, D
        r = torch.norm(E_m_1, dim=-1, p=2)
        
        if torch.any(r < 0):
            print('r negative')

        kappa_0 = distributions.get_kappa_from_r(torch.abs(r), D)
        return kappa_0

 
    def maximize_mu_0(self, E_m):
        #pdb.set_trace()
        T, K, D, _ = E_m.shape
        E_m_1 = E_m[0].squeeze(-1)                      # 1, K, D
        mu_0 = torch.nn.functional.normalize(E_m_1, dim=-1, p=2).unsqueeze(-1)
        return mu_0 

