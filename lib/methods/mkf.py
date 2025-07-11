import numpy as np
import pdb
import torch
from torch.distributions import MultivariateNormal
import torch.distributions as dist
#from sklearn.cluster import KMeans
import numpy as np
import random
import torch.nn as nn
import lib.linalg as linalg



class MixtureKalmanFilters(nn.Module):
    def __init__(self, 
                    K, 
                    D, 
                    mode=None, 
                    s=np.inf, 
                    dtype=torch.float64, 
                    mean_init_value=None, 
                    tol=1e-4, 
                    mean_init_mode='last_mean', 
                    seed=1, 
                    cov_structure='full',
                    obs_structure='full', 
                    trans_structure='full', 
                    learn_mu_0=True,
                    learn_sigma_trans=True,
                    learn_sigma_obs=True,
                    learn_sigma_0=True,
                    learn_pi=True,
                    assertions=False, 
                    kalman_update=False,
                    jitter=1e-3, 
                    regularization='jitter',
                    reg_jitter=1e-5,
                    inv_prior_only=False) -> None:
        
        super().__init__()

        self.K = K 
        self.D = D
        self.mode = mode
        self.s = s
        self.dtype = dtype
        self.dtype_min = torch.float32 if self.dtype == torch.float16 else self.dtype
        self.current_t = None
        self.tol = tol
        self.mean_init_mode = mean_init_mode
        self.mean_init_value = mean_init_value
        self.seed = seed
        self.cov_structure = cov_structure
        self.obs_structure = obs_structure
        self.trans_structure = trans_structure
        self.learn_mu_0 = learn_mu_0
        self.learn_sigma_trans = learn_sigma_trans
        self.learn_sigma_obs = learn_sigma_obs
        self.learn_sigma_0 = learn_sigma_0
        self.learn_pi = learn_pi
        self.cov_diag = True if cov_structure == 'diagonal' else False
        self.obs_diag = True if obs_structure == 'diagonal' else False
        self.trans_diag = True if trans_structure == 'diagonal' else False
        self.assertions = assertions
        self.kalman_update = kalman_update
        self.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        self.jitter = jitter
        self.regularization = regularization
        self.reg_jitter = reg_jitter
        self.inverse_only_prior = inv_prior_only
        self.test = False
        
        np.random.seed(seed)
        random.seed(seed)
        torch.manual_seed(seed)

        self.initialize_parameters()
        self.history = {}
        #pdb.set_trace()


    def initialize_parameters(self):
        I = linalg.create_identity(self.D, self.D)
        self.A = 1 * linalg.create_identity(self.K, self.D, self.D) #+ 0.01 * torch.randn(self.K, self.D, self.D)      deterministic Identity   
        self.pi = torch.ones(1, self.K) / self.K
        
        if self.trans_diag: 
            self.sigma_trans = 0.01 * torch.ones(self.D, 1)
        else: 
            self.sigma_trans = 0.01 * I #* linalg.initialize_covariance(self.D, self.D) # deterministic
        
        if self.obs_diag:
            self.sigma_obs = 0.5 * torch.ones(self.D, 1)
        else:
            self.sigma_obs = 0.5 * I # * linalg.initialize_covariance(self.D, self.D)  # deterministic, higher noise
        
        if self.cov_diag:
            self.sigma_0 = torch.ones(self.K, self.D, 1)
        else:
            self.sigma_0 = 10 * linalg.create_identity(self.K, self.D, self.D) #linalg.initialize_covariance(self.K, self.D, self.D)
        #pdb.set_trace()

        assert self.mean_init_value is not None, "provide initial mean"
        self.mu_0 = self.mean_init_value.unsqueeze(-1)
        self.post_means = self.mean_init_value.unsqueeze(0).unsqueeze(-1)

        self.sigma_obs = self.sigma_obs.to(dtype=self.dtype, device=self.device)
        self.sigma_trans = self.sigma_trans.to(dtype=self.dtype, device=self.device)
        self.A = self.A.to(dtype=self.dtype, device=self.device)
        self.mu_0 = self.mu_0.to(dtype=self.dtype, device=self.device)
        self.sigma_0 = self.sigma_0.to(dtype=self.dtype, device=self.device)
        self.pi = self.pi.to(dtype=self.dtype, device=self.device)
        self.post_means = self.post_means.to(dtype=self.dtype, device=self.device)
        self.current_t = 0
    
    def load_mean_init(self):

        # load random init in the very first time step
        if self.current_t == 0:
            mean_init = self.post_means #[:self.current_t+1]

        # set last infered mean as starting point
        elif self.current_t > 0:
            start = max(0, len(self.post_means) - (self.s - 1) )

            if self.mean_init_mode == 'last_mean':
                init_value = self.post_means[-1:]
            elif self.mean_init_mode == 'source_weights':
                init_value = self.mean_init_value.unsqueeze(-1).unsqueeze(0)
            elif self.mean_init_mode == 'prior':
                init_value = self.prior_means[-1:]

            mean_init = torch.cat([self.post_means[start:], init_value], dim=0)

        return mean_init

    def load_pi_init(self):

        if self.current_t == 0:
            pi_init = self.pi       # (1, K)

        elif self.current_t > 0:
            start = max(0, len(self.pi) - (self.s - 1) )

            init_value = torch.ones(1, self.K, device=self.device) / self.K

            pi_init = torch.cat([self.pi[start:], init_value], dim=0)

        return pi_init


    
    def em_algo_online_timestep(self, x, mask, max_iter_t0=200, max_iter=10, logger=None, wandb=None):
        x = x.to(dtype=self.dtype, device=self.device)
        mask = mask.to(device=self.device)

        ll_old = 0
        ll_list = []
        
        self.pi_t = self.load_pi_init().clone()
        self.et_1_T = self.load_mean_init().clone()

        max_iterations = max_iter_t0 if self.current_t == 0 else max_iter
        for iteration in range(max_iterations):

            #self.c, self.et_1_T, self.ett_1_T, self.ett1_2_T, self.prior_means, self.prior_covs, self.et1t1_2_T_inv_sum = 
            self.e_step(x, mask, self.sigma_obs, self.sigma_trans, self.A, self.mu_0, self.sigma_0, self.pi_t, self.et_1_T)
            #self.pi_t, self.A, self.sigma_trans, self.sigma_obs, self.mu_0, self.sigma_0 = 
            self.m_step(x, mask, self.c, self.et_1_T, self.ett_1_T, self.ett1_2_T, self.et1t1_2_T_inv_sum)

            self.pi = self.pi_t.clone() 
            self.post_means = self.et_1_T.clone() 

            ll_new = self.incomp_log_likelihood(x, mask)
            ll_list.append(ll_new)

            if logger: 
                logger.info(f'Log-likelihood iter {iteration}: {ll_new}')
            else:
                print(f'Log-likelihood iter {iteration}: {ll_new}')
            if wandb:
                wandb.log({
                            'log-likelihood': ll_new
                        })

            #if np.abs(ll_new.cpu().item() - ll_old) < self.tol:
            #    break
            ll_old = ll_new
        
        self.current_t += 1
        



    def e_step(self, x, mask, sigma_obs, sigma_trans, A, mu_0, sigma_0, pi, m):

        self.c = self.posterior_c(x=x, mask=mask, m=m, sigma_obs=sigma_obs, pi=pi)
        
        post_means, post_covs, self.prior_means, self.prior_covs = self.forward_recursion(x=x, 
                                                            mask=mask,
                                                            sigma_obs=sigma_obs, 
                                                            sigma_trans=sigma_trans, 
                                                            A=A, 
                                                            mu_0=mu_0, 
                                                            sigma_0=sigma_0, 
                                                            c=self.c)
        smoothed_post_means, self.smoothed_post_covs, Js = self.backward_recursion(post_means=post_means, 
                                                            post_covs=post_covs, 
                                                            prior_means=self.prior_means,
                                                            prior_covs=self.prior_covs, 
                                                            A=A)
        self.et_1_T, self.ett_1_T, self.ett1_2_T, self.et1t1_2_T_inv_sum = self.posterior_marginals_m(smoothed_post_means=smoothed_post_means, 
                                                            smoothed_post_covs=self.smoothed_post_covs, 
                                                            Js=Js)

        return #c, et_1_T, ett_1_T, ett1_2_T, prior_means, prior_covs, et1t1_2_T_inv_sum

    def m_step(self, x, mask, c, et_1_T, ett_1_T, ett1_2_T, et1t1_2_T_inv_sum):

        if self.learn_pi:
            self.pi_t = self.maximize_pi(post_c=c, mask=mask)
        if self.learn_sigma_obs:
            self.sigma_obs = self.maximize_sigma_obs(c, x, mask, et_1_T=et_1_T, ett_1_T=ett_1_T)
        if self.learn_mu_0:
            self.mu_0 = self.maximize_mu_0(et_1_T=et_1_T)
        if self.learn_sigma_0:
            self.sigma_0 = self.maximize_sigma_0(et_1_T=et_1_T, ett_1_T=ett_1_T)
        if self.current_t > 0 and self.learn_sigma_trans: 
            self.A = self.maximize_A(ett1_2_T=ett1_2_T, et1t1_2_T_inv_sum=et1t1_2_T_inv_sum)
            self.sigma_trans = self.maximize_sigma_trans(ett1_2_T=ett1_2_T, ett_1_T=ett_1_T, A=self.A)
            if self.sigma_obs.isnan().any() or self.sigma_trans.isnan().any() or self.sigma_0.isnan().any() or self.A.isnan().any():
                pdb.set_trace()
        
        if self.mu_0.isnan().any() or self.pi_t.isnan().any():
            pdb.set_trace()

        return #pi, A, sigma_trans, sigma_obs, mu_0, sigma_0


    ########## E-STEP ###########

    def posterior_c(self, x, mask, m, sigma_obs, pi):
        N, T, D, _ = x.shape
        T, K = pi.shape
        D, D = sigma_obs.shape

        # Ensure inputs are of correct dtype
        x = x.to(dtype=self.dtype_min, device=self.device)
        m = m.to(dtype=self.dtype_min, device=self.device)
        sigma_obs = sigma_obs.to(dtype=self.dtype_min, device=self.device)
        pi = pi.to(dtype=self.dtype_min, device=self.device)

        log_pi = torch.log(pi)

        c = torch.zeros(N, T, K, dtype=self.dtype_min, device=self.device)
        mask = mask[:, :, 0, :]     # N, T, 1  - this assumes that there are no partially observed inputs (which makes sense given we operate in feature space)

        #pdb.set_trace()
        if self.obs_diag:
            sigma_obs = linalg.embed_diagonal(sigma_obs)

        for k in range(self.K):
            for t in range(T):

                if self.obs_structure == 'full':
                    mvn = MultivariateNormal(m[t, k, :, 0], covariance_matrix=sigma_obs)
                elif self.obs_structure == 'diagonal':
                    mvn = MultivariateNormal(m[t, k, :, 0], scale_tril=torch.sqrt(sigma_obs))
                # Compute log probability of each sample
                log_prob = mvn.log_prob(x[:, t, :, 0])
                # Multiply by the prior probability (pi) and convert to actual probabilities
                c[:, t, k] = log_prob + log_pi[t, k]

        # Normalize across the K dimension
        log_prob_norm = torch.logsumexp(c, dim=-1, keepdim=True)
        c = torch.exp(c - log_prob_norm)
        

        # Assertion to check if the sum across clusters for each sample is 1
        assert torch.all(torch.isclose(c.sum(dim=-1), torch.ones_like(c.sum(dim=-1)), rtol=1e-3)), f"Sum across clusters is not 1 but {c.sum(dim=-1).mean()}"

        c = mask * c
        if c.isnan().any():
            pdb.set_trace()

        return c.to(dtype=self.dtype)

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
            if self.kalman_update: 
                local_post_mean, local_post_cov, kg = self.local_update_step_KG(x_t, mask_t, prior_mean, prior_cov, sigma_obs, c_t)
            else:
                local_post_mean, local_post_cov, kg = self.local_update_step(x_t, mask_t, prior_mean, prior_cov, sigma_obs, c_t)
            
            global_post_mean, global_post_cov = self.global_update_step(local_post_mean, local_post_cov, c_t, mask_t)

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
        
        if self.assertions:
            assert linalg.is_pos_def(post_covs, diag=self.cov_diag), "post_covs not postive semi-definite in backward_recursion"

        smoothed_post_mean = post_means[-1, :, :, :]
        smoothed_post_cov = post_covs[-1, :, :, :]

        prior_covs_inv = linalg.inverse_with_cholesky(prior_covs, jitter=self.jitter, matrix_structure=self.cov_structure)
        
        if self.assertions:
            assert linalg.is_pos_def(prior_covs_inv, diag=self.cov_diag), "prior_cov_inv not postive semi-definite in backward_recursion"
        
        J_T = linalg.mm_dm(post_covs[-1, :, :, :], linalg.mm_md(torch.transpose(A, -1, -2), prior_covs_inv[-1,:,:,:], diag=self.cov_diag), diag=self.cov_diag)

        smoothed_post_mean_list = [smoothed_post_mean]
        smoothed_post_cov_list = [smoothed_post_cov]
        J_list = [J_T]
        for t in range(2, T+1):
            post_mean = post_means[-t,:,:,:]
            prior_mean = prior_means[-t,:,:,:]      # from t=1,...,T+1
            post_cov = post_covs[-t,:,:,:]
            prior_cov_inv = prior_covs_inv[-t,:,:,:]
            prior_cov = prior_covs[-t,:,:,:]

            J = linalg.mm_dm(post_cov, linalg.mm_md(torch.transpose(A, -1, -2), prior_cov_inv, diag=self.cov_diag), diag=self.cov_diag)  # K, D, D

            smoothed_post_mean = post_mean + torch.matmul(J, (smoothed_post_mean - prior_mean))
        

            if self.assertions:
               assert linalg.is_pos_def(prior_cov, diag=self.cov_diag), "prior_cov not postive semi-definite in backward_recursion"
               assert linalg.is_pos_def(smoothed_post_cov, diag=self.cov_diag), "smoothed_post_cov not postive semi-definite in backward_recursion"
            
            
            j_cov_j = torch.matmul(linalg.mm_md(J, (smoothed_post_cov - prior_cov), diag=self.cov_diag), torch.transpose(J, -1, -2))
            
            if self.cov_diag and not self.test:
                j_cov_j = linalg.extract_diagonal(j_cov_j)
            
            if self.test: 
                post_cov = linalg.embed_diagonal(post_cov)
                smoothed_post_cov = post_cov + j_cov_j
                smoothed_post_cov = linalg.regularize(smoothed_post_cov, diag=False, regularization=self.regularization, jitter=self.reg_jitter)
            else: 
                smoothed_post_cov = post_cov + j_cov_j
                smoothed_post_cov = linalg.regularize(smoothed_post_cov, diag=self.cov_diag, regularization=self.regularization, jitter=self.reg_jitter)


            smoothed_post_mean_list.append(smoothed_post_mean)
            smoothed_post_cov_list.append(smoothed_post_cov)
            J_list.append(J)
        #pdb.set_trace()

        if self.assertions:
           assert linalg.is_pos_def(smoothed_post_cov, diag=self.cov_diag), "smoothed_post_cov not postive semi-definite in backward_recursion"

        smoothed_post_means = torch.flip(torch.stack(smoothed_post_mean_list, dim=0), dims=[0])
        smoothed_post_covs = torch.flip(torch.stack(smoothed_post_cov_list, dim=0), dims=[0])
        Js = torch.flip(torch.stack(J_list, dim=0), dims=[0])

        if smoothed_post_covs.isnan().any() or smoothed_post_means.isnan().any():
            pdb.set_trace()

        return smoothed_post_means, smoothed_post_covs, Js


    def posterior_marginals_m(self, smoothed_post_means, smoothed_post_covs, Js):
        Js_1 = Js[:-1,:,:,:] 
        
        if self.assertions:
            assert linalg.is_pos_def(smoothed_post_covs, diag=self.cov_diag), "smoothed_post_covs not postive semi-definite in posterior_marginals_m"

        et_1_T = smoothed_post_means

        if self.cov_diag:
            smoothed_post_covs = linalg.embed_diagonal(smoothed_post_covs)

        ett_1_T = smoothed_post_covs + torch.matmul(smoothed_post_means, torch.transpose(smoothed_post_means, -1, -2))
        ett_1_T = linalg.regularize(ett_1_T, diag=False, regularization=self.regularization, jitter=self.reg_jitter)

        if self.cov_diag:
            smoothed_post_covs = linalg.extract_diagonal(smoothed_post_covs)

        if self.current_t == 0: 
            et1t1_2_T = None
            ett1_2_T = None
            ett_2_T = None
            et1t1_2_T_inv_sum = None
        else:
            ett1_2_T = linalg.mm_dm(smoothed_post_covs[1:], torch.transpose(Js_1, -1, -2), diag=self.cov_diag) + torch.matmul(smoothed_post_means[1:], torch.transpose(smoothed_post_means[:-1], -1, -2))
            #et1t1_2_T = ett_1_T[:-1]
            ett_2_T = ett_1_T[1:]

            B = torch.matmul(smoothed_post_means, torch.transpose(smoothed_post_means, -1, -2))[1:].sum(0)
            #B = linalg.regularize(B, diag=False, regularization=self.regularization, jitter=self.reg_jitter)

            if self.cov_diag: 
                et1t1_2_T_inv_sum = linalg.sherman_morrison(A=smoothed_post_covs[1:].sum(0),
                                                    B=B, 
                                                    diag=self.cov_diag)
            else: 
                et1t1_2_T_inv_sum = linalg.inverse_with_cholesky(ett_1_T[:-1].sum(dim=0), jitter=self.jitter)

            if ett_1_T.isnan().any() or ett1_2_T.isnan().any() or et1t1_2_T_inv_sum.isnan().any():
                pdb.set_trace()
        
        return et_1_T, ett_1_T, ett1_2_T, et1t1_2_T_inv_sum


    def global_update_step(self, local_post_mean, local_post_cov, c, mask):
        N, K = c.shape     # index t
        N, K, D, _ = local_post_mean.shape
        mask = mask[:,0,0].unsqueeze(-1)                     # N, K

        #pdb.set_trace()
        #alpha = mask * nn.functional.normalize(c, dim=0, p=1) #(c / c.sum(dim=0, keepdim=True))      # N, K
        #c_sum = c.sum(dim=0, keepdim=True)
        #c_sum[c_sum == 0.] = 1
        #alpha = mask * c / c_sum
        alpha = mask * linalg.normalize(c, dim=0)
        alpha = alpha.unsqueeze(-1).unsqueeze(-1)            # N, K, 1, 1 
        
        if alpha.isnan().any():
            pdb.set_trace()

        global_post_mean = (alpha * local_post_mean).sum(dim=0)     # K, D, 1
        loc_glob = local_post_mean - global_post_mean.unsqueeze(0)  # N, K, D, 1
        inner_prod = torch.matmul(loc_glob, torch.transpose(loc_glob, -1, -2))
        
        if self.cov_diag:
            inner_prod = linalg.extract_diagonal(inner_prod)
        global_post_cov = (alpha * (local_post_cov + inner_prod)).sum(dim=0)
        global_post_cov = linalg.regularize(global_post_cov, diag=self.cov_diag, regularization=self.regularization, jitter=self.reg_jitter)

        if global_post_cov.isnan().any() or global_post_mean.isnan().any():
            pdb.set_trace()

        return global_post_mean, global_post_cov


    def predict_step(self, post_mean, post_cov, A, sigma_trans):
        K, D, _ = post_mean.shape      # index t
        K, D, _ = post_cov.shape    # index t
        D, _ = sigma_trans.shape

        sigma_trans = sigma_trans.unsqueeze(0)  # 1, D, D
        if self.assertions:
            assert linalg.is_pos_def(sigma_trans, diag=self.trans_diag), "sigma_trans not postive semi-definite in predict_step"
            assert linalg.is_pos_def(post_cov, diag=self.cov_diag), "post_cov not postive semi-definite in predict_step"

        next_prior_mean = torch.matmul(A, post_mean)
        
        if self.trans_diag:
            sigma_trans = linalg.embed_diagonal(sigma_trans)
        
        next_prior_cov = sigma_trans + torch.matmul(A, linalg.mm_dm(D=post_cov, M=torch.transpose(A, -1, -2), diag=self.cov_diag))
        next_prior_cov = linalg.regularize(next_prior_cov, diag=self.cov_diag, regularization=self.regularization, jitter=self.reg_jitter)
        
        if self.cov_diag:
            next_prior_cov = linalg.extract_diagonal(next_prior_cov)
        
        if self.assertions:
            assert linalg.is_pos_def(next_prior_cov, diag=self.cov_diag), "next_prior_cov not postive semi-definite in predict_step"
        
        if next_prior_cov.isnan().any() or next_prior_mean.isnan().any():
            pdb.set_trace()

        return next_prior_mean, next_prior_cov


    def local_update_step(self, x, mask, prior_mean, prior_cov, sigma_obs, c):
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
                                
        if self.assertions:
            assert linalg.is_pos_def(sigma_obs, diag=self.obs_diag), "sigma_obs not postive semi-definite in local_update_step"
            assert linalg.is_pos_def(prior_cov, diag=self.cov_diag), "prior_cov not postive semi-definite in local_update_step"

        #pdb.set_trace()
        if self.inverse_only_prior:
            sigma_obs = linalg.extract_diagonal(sigma_obs)
            prior_cov = linalg.extract_diagonal(prior_cov)
        ms_obs = 'diagonal' if self.inverse_only_prior else self.obs_structure
        ms_cov = 'diagonal' if self.inverse_only_prior else self.cov_structure
        
        c_obs = c * linalg.inverse_with_cholesky(sigma_obs, jitter=self.jitter, matrix_structure=ms_obs)         # should be masked already
        inv_prior_cov = linalg.inverse_with_cholesky(prior_cov, jitter=self.jitter, matrix_structure=ms_cov)
        inv_prior_obs = inv_prior_cov + c_obs
        matrix_structure = 'diagonal' if self.obs_structure == 'diagonal' and self.cov_structure == 'diagonal' else 'full'
        if self.inverse_only_prior:
            matrix_structure = 'diagonal'

        #inv_prior_obs = linalg.regularize(inv_prior_obs, diag=matrix_structure=='diagonal', regularization=self.regularization, jitter=self.reg_jitter)
        
        if self.assertions:
            assert linalg.is_pos_def(inv_prior_obs, diag=matrix_structure==matrix_structure), "inv_prior_obs not postive semi-definite in local_update_step"
        
        local_post_cov = linalg.inverse_with_cholesky(inv_prior_obs, jitter=self.jitter, matrix_structure=matrix_structure) 
        
        if self.inverse_only_prior:
            local_post_cov = linalg.embed_diagonal(local_post_cov)    
            inv_prior_cov = linalg.embed_diagonal(inv_prior_cov) 
            c_obs = linalg.embed_diagonal(c_obs) 

        matrix_structure = 'diagonal' if self.obs_structure == 'diagonal' and self.cov_structure == 'diagonal' else 'full'

        local_post_cov = linalg.regularize(local_post_cov, diag=self.cov_diag, regularization=self.regularization, jitter=self.reg_jitter)
        local_post_mean = linalg.mv_dv(local_post_cov, (linalg.mv_dv(inv_prior_cov, prior_mean, diag=self.cov_diag) + linalg.mv_dv(c_obs, mask * x, diag=self.obs_diag)), diag=matrix_structure=='diagonal')
        
        if local_post_cov.isnan().any() or local_post_mean.isnan().any():
            pdb.set_trace()

        return local_post_mean, local_post_cov, None


    def local_update_step_KG(self, x, mask, prior_mean, prior_cov, sigma_obs, c):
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
                                
        if self.assertions:
            assert linalg.is_pos_def(sigma_obs, diag=self.obs_diag), "sigma_obs not postive semi-definite in local_update_step"
            assert linalg.is_pos_def(prior_cov, diag=self.cov_diag), "prior_cov not postive semi-definite in local_update_step"

        innovation = 1/c * sigma_obs + prior_cov
        matrix_structure = 'diagonal' if self.obs_structure == 'diagonal' and self.cov_structure == 'diagonal' else 'full'
        
        if matrix_structure == 'diagonal':
            kalman_gain = prior_cov * linalg.inverse_with_cholesky(innovation, jitter=self.jitter, matrix_structure=matrix_structure)
            local_post_cov = (torch.ones_like(kalman_gain, device=self.device) - kalman_gain) * prior_cov
            local_post_mean = prior_mean + kalman_gain * (mask * x - prior_mean)
        
        elif matrix_structure == 'full': ## could be simplified
            kalman_gain = torch.matmul(prior_cov, linalg.inverse_with_cholesky(innovation, jitter=self.jitter, matrix_structure=matrix_structure))
            ident = torch.eye(kalman_gain.shape[-1], device=self.device).unsqueeze(0).unsqueeze(0)
            local_post_cov = torch.matmul(ident - kalman_gain, prior_cov)
            local_post_cov = linalg.regularize(local_post_cov, diag=matrix_structure=='diagonal', regularization=self.regularization, jitter=self.reg_jitter)
            local_post_mean = prior_mean + torch.matmul(kalman_gain, mask * x - prior_mean)

        return local_post_mean, local_post_cov, kalman_gain

    ########## M-STEP ###########

    def maximize_pi(self, post_c, mask):
        N, T, D, _ = mask.shape
        N, T, K = post_c.shape

        pi = post_c.sum(axis=0) / mask[:,:,0].sum(axis=0)   # mask: N, T, 1
        norm = torch.sum(pi, dim=1)
        if not torch.isclose(norm, torch.ones_like(norm)).all(): #, f'sum of pi_tk is not 1 but {norm}':
            pdb.set_trace()
        return pi


    def maximize_A(self, ett1_2_T, et1t1_2_T_inv_sum):
        t_1, K, D, D = ett1_2_T.shape
        K, D, D = et1t1_2_T_inv_sum.shape
        ett1_2_T_sum = ett1_2_T.sum(dim=0)
        
        A = torch.matmul(ett1_2_T_sum, et1t1_2_T_inv_sum)

        return A



    def maximize_sigma_trans(self, ett1_2_T, ett_1_T, A):
        t_1, K, D, D = ett_1_T[1:].shape
        summands1 = ett_1_T[1:] - torch.matmul(ett1_2_T, torch.transpose(A, -1, -2))
        summands2 = - torch.matmul(A, torch.transpose(ett1_2_T, -1, -2)) + torch.matmul(torch.matmul(A, ett_1_T[:-1]), torch.transpose(A, -1, -2))
        sigma_trans = torch.sum(summands1 + summands2, dim=[0,1]) / ((t_1)*K)
        sigma_trans = linalg.regularize(sigma_trans, diag=self.trans_diag, regularization=self.regularization, jitter=self.reg_jitter)
        
        if self.trans_diag:
            sigma_trans = linalg.extract_diagonal(sigma_trans)
        
        if self.assertions:
            assert linalg.is_pos_def(sigma_trans, diag=self.trans_diag), "sigma_trans not postive semi-definite in maximize_sigma_trans"    

        return sigma_trans



    def maximize_sigma_obs(self, c, x, mask, et_1_T, ett_1_T):
        T, K, D, _ = et_1_T.shape
        T, K, D, D = ett_1_T.shape
        N, T, K = c.shape
        N, T, D, _ = x.shape

        ett_1_T = ett_1_T.unsqueeze(0)              # 1, T, K, D, D 
        et_1_T = et_1_T.unsqueeze(0)                # 1, T, K, D, 1 
        x = x.unsqueeze(2)                          # N, T, 1, D, 1
        mask = mask.unsqueeze(2)                    # N, T, 1, D, 1
        c = c.unsqueeze(-1).unsqueeze(-1)           # N, T, K, 1, 1
        x = mask * x

        m1 = torch.matmul(x, x.transpose(-1, -2))
        m2 = torch.matmul(et_1_T, torch.transpose(x, -1, -2))
        sum1 = m1 - m2
        del m1, m2, mask
        m3 = torch.matmul(x, torch.transpose(et_1_T, -1, -2))
        del et_1_T, x 
        sum2 = - m3 + ett_1_T
        del m3, ett_1_T
        nom = c * (sum1 + sum2)
        del sum1, sum2
        sigma_obs = nom.sum(dim=[0,1,2]) / c.sum()
        del nom, c
        sigma_obs = linalg.regularize(sigma_obs, diag=self.obs_diag, regularization=self.regularization, jitter=self.reg_jitter)

        if self.obs_diag:
            sigma_obs = linalg.extract_diagonal(sigma_obs)
        if self.assertions:
            assert linalg.is_pos_def(sigma_obs, diag=self.obs_diag), "sigma_obs not postive semi-definite in maximize_sigma_obs"    

        return sigma_obs



    def maximize_mu_0(self, et_1_T):
        return et_1_T[0]


    def maximize_sigma_0(self, et_1_T, ett_1_T):
        sigma_0 = ett_1_T[0] - torch.matmul(et_1_T[0], torch.transpose(et_1_T[0], -1, -2))
        sigma_0 = linalg.regularize(sigma_0, diag=self.cov_diag, regularization=self.regularization, jitter=self.reg_jitter)
        if self.assertions:
            assert linalg.is_pos_def(sigma_0, diag=self.cov_diag), "sigma_0 not postive semi-definite in maximize_sigma_0"
        if self.cov_diag: 
            sigma_0 = linalg.extract_diagonal(sigma_0)
        
        return sigma_0


    def incomp_log_likelihood(self, x, mask):
        x = x
        N, T, D, _ = x.shape

        sigma_obs = self.sigma_obs.unsqueeze(0).unsqueeze(0)      # 1, 1, D, D
        pi = self.pi.unsqueeze(0)                                 # 1, T, K 
        prior_means = self.prior_means[:-1]                            # T, K, D, 1 
        prior_covs = self.prior_covs[:-1]                               # T, K, D, D 
        x = x.unsqueeze(2)                                                # N, T, 1, D, 1
        mask = mask[:, :, 0, 0]                              # N, T

        #pdb.set_trace()
        if self.cov_diag and self.obs_diag:
            scale_tril = linalg.embed_diagonal(torch.sqrt(prior_covs + sigma_obs))

            ssm = dist.MultivariateNormal(loc=prior_means.squeeze(-1), 
                                            scale_tril=scale_tril) 
        else: 
            if self.cov_diag:
                prior_covs = linalg.embed_diagonal(prior_covs)
            if self.obs_diag:
                sigma_obs = linalg.embed_diagonal(sigma_obs)
            if torch.isnan(prior_covs + sigma_obs).any():
                pdb.set_trace()
            ssm = dist.MultivariateNormal(loc=prior_means.squeeze(-1), 
                                            covariance_matrix=prior_covs + sigma_obs) 

        # sum over k
        lik_mix = torch.sum(pi * torch.exp(ssm.log_prob(x.squeeze(-1))), dim=-1)
        ll = torch.sum(mask * torch.log(lik_mix))

        return ll






