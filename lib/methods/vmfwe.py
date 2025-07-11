import torch
import torch.nn as nn
from torchvision.models.feature_extraction import get_graph_node_names
from torchvision.models.feature_extraction import create_feature_extractor
import torch.distributions as dist
from copy import deepcopy
import numpy as np
import pdb

from lib.methods.mvmf import vmf_vi
from lib import distributions
from lib.models.TransformerFeatureExtractor import TransformerFeatureExtractor
from lib.models.ResNet import ResNetModel

from wildtime.networks.article import ArticleNetwork
from wildtime.networks.fmow import FMoWNetwork
from wildtime.networks.yearbook import YearbookNetwork
from wildtime.networks.mimic import Transformer
from timm.models.vision_transformer import VisionTransformer


class vMFWE(nn.Module):

    def __init__(
        self,
        model,
        s,
        jitter=1e-5,
        steps=1,
        prediction_mode="post_mean",
        mean_init_mode="post_mean",
        episodic=False,
        reset_every=None,
        batch_norm=False,
        eps=1e-5,
        momentum=0.1,
        reset_stats=False,
        no_stats=False,
        ckpt=None,
        class_specific_kappa_obs=True,
        class_specific_kappa_trans=True,
        compute_log_partition=False,
        learn_mu_0=True,
        learn_kappa_trans=True,
        learn_kappa_obs=True,
        learn_kappa_0=True,
        learn_pi=True,
        reset_kappa_obs=False,
        reset_kappa_trans=False,
        trans_noise_init=1000,
        obs_noise_init=100,
        sample=False,
        # return_logits=False
        return_logits=True,
    ):

        super().__init__()

        self.model = model
        self.model_state = deepcopy(self.model.state_dict())

        self.jitter = jitter
        self.batch_norm = batch_norm
        self.eps = eps
        self.momentum = momentum
        self.reset_stats = reset_stats
        self.no_stats = no_stats
        self.ckpt = ckpt
        self.prediction_mode = prediction_mode
        self.steps = steps
        self.past_features = []
        self.past_mask = []
        self.episodic = episodic
        self.reset_every = reset_every
        self.compare = False
        self.n_samples = 10
        self.sample = sample
        self.return_logits = return_logits

        self.adaptation_steps = 0

        self.feature_extractor, self.classifier_current_weights = self.split_model()

        self.classifier_source_weights = deepcopy(self.classifier_current_weights)
        self.n_classes, self.feature_dim = self.classifier_source_weights.shape
        # print(f'n_classes: {self.n_classes}, feature_dim: {self.feature_dim}')

        self.mkf = vmf_vi(
            K=self.n_classes,
            D=self.feature_dim,
            s=s,
            dtype=torch.float64,
            tol=1e-4,
            seed=1,
            mean_init_value=self.classifier_source_weights,
            mean_init_mode=mean_init_mode,
            class_specific_kappa_obs=class_specific_kappa_obs,
            class_specific_kappa_trans=class_specific_kappa_trans,
            compute_log_partition=compute_log_partition,
            learn_mu_0=learn_mu_0,
            learn_kappa_trans=learn_kappa_trans,
            learn_kappa_obs=learn_kappa_obs,
            learn_kappa_0=learn_kappa_0,
            learn_pi=learn_pi,
            trans_noise_init=trans_noise_init,
            obs_noise_init=obs_noise_init,
            prediction_mode=self.prediction_mode,
            reset_kappa_obs=reset_kappa_obs,
            reset_kappa_trans=reset_kappa_trans,
        )

    def split_model(self):
        # pdb.set_trace()

        if isinstance(self.model, ArticleNetwork):
            feature_extractor = self.model.featurizer
            classifier_current_weights = self.model.classifier.weight

        elif isinstance(self.model, Transformer):
            feature_extractor = TransformerFeatureExtractor(self.model)
            classifier_current_weights = self.model.fc.weight

        # ImageNetV2
        elif isinstance(self.model, nn.Sequential) and self.model.model:
            _, eval_nodes = get_graph_node_names(self.model)
            feature_extractor = create_feature_extractor(
                self.model, return_nodes={eval_nodes[-2]: "before_classifier"}
            )
            classifier_current_weights = self.model.model.fc.weight

        elif isinstance(self.model, ResNetModel):
            # pdb.set_trace()
            _, eval_nodes = get_graph_node_names(self.model)
            feature_extractor = create_feature_extractor(
                self.model, return_nodes={eval_nodes[-2]: "before_classifier"}
            )
            classifier_current_weights = self.model.base_model.fc.weight

        elif isinstance(self.model, VisionTransformer):
            feature_extractor = self.model.forward_features
            classifier_current_weights = self.model.head.weight

        else:
            _, eval_nodes = get_graph_node_names(self.model)
            feature_extractor = create_feature_extractor(
                self.model, return_nodes={eval_nodes[-2]: "before_classifier"}
            )

            if "network" in eval_nodes[-1]:
                assert isinstance(self.model.network, nn.Sequential)
                attr, number = eval_nodes[-1].split(".")
                classifier_current_weights = getattr(self.model.network, number).weight
            else:
                classifier_current_weights = getattr(self.model, eval_nodes[-1]).weight

        if self.batch_norm:
            feature_extractor = self.enable_bn(
                feature_extractor, self.eps, self.momentum, self.reset_stats, self.no_stats
            )
            print("BN enabled")

        classifier_current_weights = nn.Parameter(nn.functional.normalize(classifier_current_weights, p=2, dim=1))

        return feature_extractor, classifier_current_weights

    def forward(self, x, return_uncertainty=False):
        self.adaptation_steps += 1
        if self.episodic:
            if self.adaptation_steps % self.reset_every == 0:
                print("Episodic RESET")
                self.reset()

        outputs = self.forward_and_adapt(x, return_uncertainty)

        return outputs

    def forward_and_adapt(self, x, return_uncertainty=False):
        # no gradients required
        with torch.no_grad():
            # pdb.set_trace()
            if (
                isinstance(self.model, ArticleNetwork)
                or isinstance(self.model, Transformer)
                or isinstance(self.model, VisionTransformer)
            ):
                features = self.feature_extractor(x).to(device=self.mkf.device, dtype=self.mkf.dtype)
            else:
                features = self.feature_extractor(x)["before_classifier"].to(
                    device=self.mkf.device, dtype=self.mkf.dtype
                )

            self.past_features.append(features)
            start = 0 if self.mkf.current_t < self.mkf.s else -self.mkf.s
            self.past_features = self.past_features[start:]

            x, mask = self.pad_and_concat(self.past_features)

            self.mkf.em_algo_online_timestep(
                x=x.unsqueeze(-1), mask=mask.unsqueeze(-1), max_iter_t0=self.steps, max_iter=self.steps
            )

            infered_weights = self.mkf.psi[-1].squeeze()
            infered_weights = nn.functional.normalize(infered_weights, p=2, dim=1)
            self.classifier_current_weights = torch.nn.Parameter(infered_weights)
            # torch.save(infered_weights, f'/home/mschirm/cotta/repo/saved/cifar10/lgfe_BN=False_NORMALIZE=True/gaussian_noise/weights_{self.mkf.current_t}.pt')
            if return_uncertainty:
                distances = torch.cdist(features, self.classifier_current_weights)
                min_distances, _ = distances.min(dim=1)  # Minimum distance to any class prototype

            features = nn.functional.normalize(features, p=2, dim=1)
            class_probs = self.predict_labels(features, mask)

        if return_uncertainty:
            return class_probs, min_distances
        else:
            return class_probs

    def forward_not_adapt(self, x, return_uncertainty=False):
        assert self.return_logits
        with torch.no_grad():
            # pdb.set_trace()
            if (
                isinstance(self.model, ArticleNetwork)
                or isinstance(self.model, Transformer)
                or isinstance(self.model, VisionTransformer)
            ):
                features = self.feature_extractor(x).to(device=self.mkf.device, dtype=self.mkf.dtype)
            else:
                features = self.feature_extractor(x)["before_classifier"].to(
                    device=self.mkf.device, dtype=self.mkf.dtype
                )
            if return_uncertainty:
                # Compute distances to prototypes
                distances = torch.cdist(features, self.classifier_current_weights)
                min_distances, _ = distances.min(dim=1)  # Minimum distance to any class prototype
            features = nn.functional.normalize(features, p=2, dim=1)
            logits = torch.matmul(features, self.classifier_current_weights.T)

        if self.return_logits:
            if return_uncertainty:
                return logits.squeeze(-1), min_distances
            else:
                return logits.squeeze(-1)
        else:
            raise NotImplementedError("Not implemented")

    def predict_labels(self, features, mask):

        if self.prediction_mode == "post_mean":
            logits = torch.matmul(features, self.classifier_current_weights.T)
            class_probs = torch.softmax(logits, dim=-1)

            if self.sample:
                samples = self.sample_weights()
                sampled_logits = torch.matmul(features.unsqueeze(0), samples.transpose(-1, -2))
                sm = torch.softmax(sampled_logits, dim=-1)
                class_probs = sm.mean(dim=0)

        elif self.prediction_mode in ["cluster_assignment_pre", "cluster_assignment_post"]:
            mask = mask[:, -1, 0].to(dtype=torch.bool)
            class_probs = self.mkf.E_c[mask, -1, :]

        if self.return_logits:
            return logits.squeeze(-1)
        else:
            return class_probs.squeeze(-1)

    def sample_weights(self):
        samples = torch.zeros(self.n_samples, self.n_classes, self.feature_dim).to(
            dtype=self.mkf.dtype, device=self.mkf.device
        )
        for k in range(self.n_classes):
            mu = self.classifier_current_weights[k]
            kappa = self.mkf.gamma[-1, k]
            vmf = distributions.vMF(self.feature_dim, mu=mu, kappa=kappa, device=self.mkf.device)
            samples[:, k] = vmf.sample(N=self.n_samples)
        return samples  # (n_samples, K, D)

    def reset(self):
        self.__init__(
            model=self.model,
            s=self.mkf.s,
            jitter=self.jitter,
            steps=self.steps,
            prediction_mode=self.prediction_mode,
            mean_init_mode=self.mkf.mean_init_mode,
            episodic=self.episodic,
            reset_every=self.reset_every,
            batch_norm=self.batch_norm,
            eps=self.eps,
            momentum=self.momentum,
            reset_stats=self.reset_stats,
            no_stats=self.no_stats,
            ckpt=self.ckpt,
            class_specific_kappa_obs=self.mkf.class_specific_kappa_obs,
            class_specific_kappa_trans=self.mkf.class_specific_kappa_trans,
            compute_log_partition=self.mkf.compute_log_partition,
            learn_mu_0=self.mkf.learn_mu_0,
            learn_kappa_trans=self.mkf.learn_kappa_trans,
            learn_kappa_obs=self.mkf.learn_kappa_obs,
            learn_kappa_0=self.mkf.learn_kappa_0,
            learn_pi=self.mkf.learn_pi,
            reset_kappa_obs=self.mkf.reset_kappa_obs,
            reset_kappa_trans=self.mkf.reset_kappa_trans,
            trans_noise_init=self.mkf.trans_noise_init,
            obs_noise_init=self.mkf.obs_noise_init,
            sample=self.sample,
        )

    def likelihood_ratio(self, x, mask):
        with torch.no_grad():

            self.source_ll = self.likelihood(x[:, -1, :], mask, means=self.classifier_source_weights)
            self.adapted_ll = self.likelihood(x[:, -1, :], mask, means=self.classifier_current_weights)

    def likelihood(self, x, mask, means):
        N, D = x.shape
        kappa_obs = self.mkf.kappa_obs  # .unsqueeze(0)                     #    K
        pi = self.mkf.pi_t[-1]  #    K
        x = x  # N, 1, D
        mask = mask[:, 0, 0]  # N, 1
        # prior_means = self.prior_means[:-1]                             # T, K, D, 1
        # prior_covs = self.prior_covs[:-1]                               # T, K, D, D
        log_mix = torch.zeros(N, self.mkf.K, device=self.mkf.device)
        for k in range(self.mkf.K):
            vmf = distributions.vMF(x_dim=self.feature_dim, mu=means[k], kappa=kappa_obs[k], device=self.mkf.device)
            log_prob = vmf(x, compute_log_partition=True)
            log_mix[:, k] = torch.log(pi[k]) + log_prob

        ll = torch.sum(mask * torch.logsumexp(log_mix, dim=-1))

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
                mask = torch.cat(
                    [
                        torch.ones(tensor.size(0), *tensor.shape[1:], device=tensor.device),
                        torch.zeros(pad_size, *tensor.shape[1:], device=tensor.device),
                    ],
                    dim=0,
                )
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
                    del state["weight"], state["bias"]
                for ns, s in state.items():
                    stats.append(s)
                    names.append(f"{nm}.{ns}")
        return stats, names
