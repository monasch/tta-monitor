from copy import deepcopy
import numpy as np
import pdb

import torch
import torch.nn as nn
from torchvision.models.feature_extraction import get_graph_node_names
from torchvision.models.feature_extraction import create_feature_extractor
import torch.distributions as dist

from lib.methods.mkf import MixtureKalmanFilters
import lib.linalg as linalg
#from lib.methods.mkf_old import MixtureKalmanFilters


class LGFE(nn.Module):

    def __init__(self, model, 
                    s, 
                    cov_structure, 
                    jitter=1e-5, 
                    reg_jitter=1e-5, 
                    regularization='jitter',
                    steps=1,
                    prediction_mode='post_mean',
                    mean_init_mode='post_mean',
                    learn_mu_0=True,
                    learn_sigma_trans=True,
                    learn_sigma_obs=True,
                    learn_sigma_0=True,
                    learn_pi=True,
                    episodic=False,
                    reset_every=None,
                    inv_prior_only=False,
                    batch_norm=False,
                    eps=1e-5, 
                    momentum=0.1,
                    reset_stats=False, 
                    no_stats=False, 
                    ckpt=None, 
                    normalize=False,
                    sample=False):

        super().__init__()
        #pdb.set_trace()

        self.model = model
        self.model_state = deepcopy(self.model.state_dict())

        self.batch_norm = batch_norm
        self.eps = eps
        self.momentum = momentum
        self.reset_stats = reset_stats
        self.no_stats = no_stats
        self.ckpt = ckpt
        self.normalize = normalize
        self.steps = steps
        self.past_features = []
        self.past_mask = []
        self.episodic = episodic
        self.reset_every = reset_every
        self.prediction_mode = prediction_mode
        self.compare = False
        self.adaptation_steps = 0
        self.sample = sample
        self.n_samples = 100


        # get feature extractor
        _, eval_nodes = get_graph_node_names(self.model)
        self.feature_extractor = create_feature_extractor(self.model, return_nodes={eval_nodes[-2]: 'before_classifier'})
        if self.batch_norm: 
            self.feature_extractor = self.enable_bn(self.feature_extractor, self.eps, self.momentum, self.reset_stats, self.no_stats)
            print('BN enabled')
        #print(f'Last layer: {eval_nodes[-1]}')

        # Get classifier weight matrix
        if 'network' in eval_nodes[-1]:
            assert isinstance(self.model.network, nn.Sequential)
            attr, number = eval_nodes[-1].split('.')
            self.classifier_current_weights = getattr(self.model.network, number).weight
        else:
            self.classifier_current_weights = getattr(self.model, eval_nodes[-1]).weight
        
        if self.normalize:
            self.classifier_current_weights = nn.Parameter(nn.functional.normalize(self.classifier_current_weights, p=2, dim=1))
        self.classifier_source_weights = deepcopy(self.classifier_current_weights)
        self.n_classes, self.feature_dim = self.classifier_source_weights.shape
        #print(f'n_classes: {self.n_classes}, feature_dim: {self.feature_dim}')
        
        self.mkf = MixtureKalmanFilters(
                                K=self.n_classes, 
                                D=self.feature_dim, 
                                mode='online', 
                                s=s, 
                                dtype=torch.float64, 
                                mean_init_value=self.classifier_source_weights, 
                                tol=1e-4, 
                                mean_init_mode=mean_init_mode, 
                                seed=1, 
                                cov_structure=cov_structure,
                                obs_structure=cov_structure, 
                                trans_structure=cov_structure,
                                learn_mu_0=learn_mu_0,
                                learn_sigma_trans=learn_sigma_trans,
                                learn_sigma_obs=learn_sigma_obs,
                                learn_sigma_0=learn_sigma_0,
                                learn_pi=learn_pi, 
                                assertions=False, 
                                kalman_update=False,
                                jitter=jitter, 
                                reg_jitter=reg_jitter,
                                regularization=regularization,
                                inv_prior_only=inv_prior_only,
                    )
                    

    def forward(self, x):
        self.adaptation_steps += 1
        if self.episodic:
            if self.adaptation_steps % self.reset_every == 0:
                print('Episodic RESET')
                self.reset()

        outputs = self.forward_and_adapt(x)

        return outputs

    def forward_and_adapt(self, x):
        # no gradients required
        with torch.no_grad():
            #pdb.set_trace()
            features = self.feature_extractor(x)['before_classifier'].to(device=self.mkf.device, dtype=self.mkf.dtype)
            if self.normalize:
                features = nn.functional.normalize(features, p=2, dim=1)

            self.past_features.append(features)
            start = 0 if self.mkf.current_t < self.mkf.s else - self.mkf.s 
            self.past_features = self.past_features[start:]

            x, mask = self.pad_and_concat(self.past_features)
            
            self.mkf.em_algo_online_timestep(x=x.unsqueeze(-1), mask=mask.unsqueeze(-1), max_iter_t0=self.steps, max_iter=self.steps)

            infered_weights = self.mkf.post_means[-1].squeeze()
            if self.normalize:
                infered_weights = nn.functional.normalize(infered_weights, p=2, dim=1)
            self.classifier_current_weights = torch.nn.Parameter(infered_weights)
            #torch.save(infered_weights, f'/home/mschirm/cotta/repo/saved/cifar10/lgfe_BN=False_NORMALIZE=True/gaussian_noise/weights_{self.mkf.current_t}.pt')

            self.likelihood_ratio(x, mask)

            class_probs = self.predict_labels(features, mask)
            if self.compare: 
                self.compare_confs(x, mask, features, class_probs)
                
        return class_probs

    def predict_labels(self, features, mask):

        if self.prediction_mode == 'post_mean':
            logits = torch.matmul(features, self.classifier_current_weights.T) 
            class_probs = torch.softmax(logits, dim=-1)
            
            if self.sample:
                samples = self.sample_weights()
                sampled_logits = torch.matmul(features.unsqueeze(0), samples.transpose(-1, -2)) 
                sm = torch.softmax(sampled_logits, dim=-1)
                class_probs = sm.mean(dim=0)

        elif self.prediction_mode in ['cluster_assignment_pre', 'cluster_assignment_post']:
            #pdb.set_trace()
            mask = mask[:, -1, 0].to(dtype=torch.bool)
            class_probs = self.mkf.c[mask,-1,:] 

        return class_probs.squeeze(-1)


    def sample_weights(self):
        samples = torch.zeros(self.n_samples, self.n_classes, self.feature_dim).to(dtype=self.mkf.dtype, device=self.mkf.device)
        mvn = dist.MultivariateNormal(self.classifier_current_weights, self.mkf.smoothed_post_covs[-1])
        samples = mvn.sample((self.n_samples,))
        return samples  # (n_samples, K, D)


    def reset(self):
        self.__init__(model=self.model, 
                        s=self.mkf.s, 
                        cov_structure=self.mkf.cov_structure, 
                        jitter=self.mkf.jitter, 
                        reg_jitter=self.mkf.reg_jitter, 
                        regularization=self.mkf.regularization,
                        steps=self.steps, 
                        prediction_mode=self.prediction_mode,
                        mean_init_mode=self.mkf.mean_init_mode,
                        learn_mu_0=self.mkf.learn_mu_0,
                        learn_sigma_trans=self.mkf.learn_sigma_trans,
                        learn_sigma_obs=self.mkf.learn_sigma_obs,
                        learn_sigma_0=self.mkf.learn_sigma_0,
                        learn_pi=self.mkf.learn_pi, 
                        episodic=self.episodic,
                        reset_every=self.reset_every,
                        inv_prior_only=self.mkf.inverse_only_prior, 
                        batch_norm=self.batch_norm,
                        eps=self.eps, 
                        momentum=self.momentum,
                        reset_stats=self.reset_stats, 
                        no_stats=self.no_stats,
                        ckpt=self.ckpt, 
                        normalize=self.normalize,
                        sample=self.sample)

    def likelihood_ratio(self, x, mask):
        with torch.no_grad():

            self.source_ll = self.likelihood(x[:,-1,:], mask, means=self.classifier_source_weights)
            self.adapted_ll = self.likelihood(x[:,-1,:], mask, means=self.classifier_current_weights)


    def likelihood(self, x, mask, means):
        #pdb.set_trace()
        sigma_obs = self.mkf.sigma_obs.unsqueeze(0)                     # 1, D, D
        pi = self.mkf.pi_t[-1]                                              # 1, K 
        x = x.unsqueeze(1)                                                # N, 1, D
        mask = mask[:, 0, 0]                                               # N, 1
        #prior_means = self.prior_means[:-1]                            # T, K, D, 1 
        #prior_covs = self.prior_covs[:-1]                               # T, K, D, D 

        ssm = dist.MultivariateNormal(loc=means, covariance_matrix=sigma_obs) 

        # sum over k
        lik_mix = torch.sum(pi * torch.exp(ssm.log_prob(x)), dim=-1)
        ll = torch.sum(mask * torch.log(lik_mix))

        return ll




    def pad_and_concat(self, tensor_list):
        # Determine the maximum batch size
        max_batch_size = max(tensor.size(0) for tensor in tensor_list)
        
        padded_tensors = []
        masks = []
        
        for tensor in tensor_list:
            # Calculate padding size for the batch dimension
            pad_size = max_batch_size - tensor.size(0)
            
            # Pad tensor along the batch dimension if needed
            if pad_size > 0:
                padding = torch.zeros((pad_size, *tensor.shape[1:]), device=tensor.device, dtype=tensor.dtype)
                padded_tensor = torch.cat([tensor, padding], dim=0)
                # Create mask for current tensor
                mask = torch.cat([torch.ones(tensor.size(0), *tensor.shape[1:], device=tensor.device),
                                torch.zeros(pad_size, *tensor.shape[1:], device=tensor.device)], dim=0)
            else:
                padded_tensor = tensor
                mask = torch.ones_like(tensor)
            
            padded_tensors.append(padded_tensor.unsqueeze(1))  # Add a new dimension for time
            masks.append(mask.unsqueeze(1))  # Same for mask

        # Concatenate all tensors and masks along the new time dimension (1)
        concatenated_tensor = torch.cat(padded_tensors, dim=1)
        concatenated_mask = torch.cat(masks, dim=1)
        
        return concatenated_tensor, concatenated_mask


    def enable_bn(self, model, eps, momentum, reset_stats, no_stats):
        """Configure model for adaptation by test-time normalization."""
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                # use batch-wise statistics in forward
                m.train()
                # configure epsilon for stability, and momentum for updates
                m.eps = eps
                m.momentum = momentum
                if reset_stats:
                    # reset state to estimate test stats without train stats
                    m.reset_running_stats()
                if no_stats:
                    # disable state entirely and use only batch stats
                    m.track_running_stats = False
                    m.running_mean = None
                    m.running_var = None
        return model


    def collect_stats(self, model):
        """Collect the normalization stats from batch norms.

        Walk the model's modules and collect all batch normalization stats.
        Return the stats and their names.
        """
        stats = []
        names = []
        for nm, m in model.named_modules():
            if isinstance(m, nn.BatchNorm2d):
                state = m.state_dict()
                if m.affine:
                    del state['weight'], state['bias']
                for ns, s in state.items():
                    stats.append(s)
                    names.append(f"{nm}.{ns}")
        return stats, names

    def compare_confs(self, x, mask, features, class_probs):

        if self.mkf.current_t == 1: 
            self.mkf_comp = MixtureKalmanFilters(
                                K=self.n_classes, 
                                D=self.feature_dim, 
                                mode='online', 
                                s=self.mkf.s, 
                                dtype=torch.float64, 
                                mean_init_value=self.classifier_source_weights, 
                                tol=1e-4, 
                                mean_init_online='last_post', 
                                seed=1, 
                                cov_structure='diagonal',
                                obs_structure='diagonal', 
                                trans_structure='diagonal', 
                                assertions=False, 
                                kalman_update=False,
                                jitter=self.mkf.jitter, 
                                reg_jitter=self.mkf.reg_jitter,
                                regularization=self.mkf.regularization,
                                inv_prior_only=False,
                                test=False
                    )
        
        self.mkf_comp.em_algo_online_timestep(x=x.unsqueeze(-1), mask=mask.unsqueeze(-1), max_iter_t0=self.steps, max_iter=self.steps)
        
        #pdb.set_trace()

        A_diff = torch.mean(self.mkf.A - self.mkf_comp.A)
        pi_diff = torch.mean(self.mkf.pi - self.mkf_comp.pi)
        c_diff = torch.mean(self.mkf.c - self.mkf_comp.c)
        post_means_diff = torch.mean(self.mkf.post_means - self.mkf_comp.post_means)
        ett_1_T_diff = torch.mean(self.mkf.ett_1_T - self.mkf_comp.ett_1_T)
        sigma_obs_diff = torch.mean(self.mkf.sigma_obs - linalg.embed_diagonal(self.mkf_comp.sigma_obs))
        sigma_trans_diff = torch.mean(self.mkf.sigma_trans - linalg.embed_diagonal(self.mkf_comp.sigma_trans))
        prior_covs_diff = torch.mean(self.mkf.prior_covs - linalg.embed_diagonal(self.mkf_comp.prior_covs))
        prior_means_diff = torch.mean(self.mkf.prior_means - self.mkf_comp.prior_means)

        print(f'\n')
        print(f'A_diff: {A_diff:.3f}')
        print(f'pi_diff: {pi_diff:.3f}')
        print(f'c_diff: {c_diff:.3f}')
        print(f'post_means_diff: {post_means_diff:.3f}')
        print(f'ett_1_T_diff: {ett_1_T_diff:.3f}')
        print(f'sigma_obs_diff: {sigma_obs_diff:.3f}')
        print(f'sigma_trans_diff: {sigma_trans_diff:.3f}')
        print(f'prior_covs_diff: {prior_covs_diff:.3f}')
        print(f'prior_means_diff: {prior_means_diff:.3f}')

        if self.mkf.current_t > 1: 
            ett1_2_T_diff = torch.mean(self.mkf.ett1_2_T - self.mkf_comp.ett1_2_T)
            et1t1_2_T_inv_sum_diff = torch.mean(self.mkf.et1t1_2_T_inv_sum - self.mkf_comp.et1t1_2_T_inv_sum)
            print(f'ett1_2_T_diff: {ett1_2_T_diff:.3f}')
            print(f'et1t1_2_T_inv_sum_diff: {et1t1_2_T_inv_sum_diff:.3f}')

        infered_weights = self.mkf_comp.post_means[-1].squeeze()
        if self.normalize:
            infered_weights = nn.functional.normalize(infered_weights, p=2, dim=1)
        class_probs_comp = self.predict_labels(features, mask)
        class_probs_diff = torch.mean(class_probs_comp - class_probs)
        print(f'class_probs_diff: {class_probs_diff:.3f}')
        print(f'\n')
