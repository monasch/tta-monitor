# The code is modified from domainbed.algorithms

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.autograd as autograd

import copy
import numpy as np
import pdb

from torchvision.models.feature_extraction import get_graph_node_names
from torchvision.models.feature_extraction import create_feature_extractor

from lib.models.TransformerFeatureExtractor import TransformerFeatureExtractor
from lib.models.ResNet import ResNetModel
from timm.models.vision_transformer import VisionTransformer

from wildtime.networks.article import ArticleNetwork
from wildtime.networks.fmow import FMoWNetwork
from wildtime.networks.yearbook import YearbookNetwork
from wildtime.networks.mimic import Transformer


class T3A(nn.Module):
    """
    Test Time Template Adjustments (T3A)
    """

    def __init__(self, model, args):
        super().__init__()

        self.model = model
        self.featurizer, self.classifier_current_weights, self.classifier = self.split_model()
        num_classes, self.feature_dim = self.classifier_current_weights.shape

        # print(self.classifier.weight.shape)
        # # check if the weights are normalized
        # print(self.classifier.weight.norm(dim=1).shape)
        # print(self.classifier.weight.norm(dim=1))
        # assert False

        # self.featurizer = algorithm.featurizer
        # self.classifier = algorithm.classifier

        warmup_supports = self.classifier.weight.data
        self.warmup_supports = warmup_supports
        warmup_prob = self.classifier(self.warmup_supports)
        self.warmup_ent = softmax_entropy(warmup_prob)
        self.warmup_labels = torch.nn.functional.one_hot(warmup_prob.argmax(1), num_classes=num_classes).float()

        self.supports = self.warmup_supports.data
        self.labels = self.warmup_labels.data
        self.ent = self.warmup_ent.data

        # self.filter_K = hparams['filter_K']
        self.filter_K = args.T3A.FILTER_K
        self.num_classes = num_classes
        self.softmax = torch.nn.Softmax(-1)
        self.args = args

    def __call__(self, x, adapt=True, return_uncertainty=False, normalize_weights=True):
        return self.forward(x, adapt, return_uncertainty, normalize_weights)

    def forward(self, x, adapt=True, return_uncertainty=False, normalize_weights=True):
        # if not self.hparams['cached_loader']:
        if not self.args.T3A.CACHED_LOADER:
            if isinstance(self.model, VisionTransformer):
                z = self.featurizer(x)
            else:
                z = self.featurizer(x)["before_classifier"]
        else:
            z = x
        if adapt:
            # online adaptation
            p = self.classifier(z)
            yhat = torch.nn.functional.one_hot(p.argmax(1), num_classes=self.num_classes).float()
            ent = softmax_entropy(p)

            # prediction
            self.supports = self.supports.to(z.device)
            self.labels = self.labels.to(z.device)
            self.ent = self.ent.to(z.device)
            self.supports = torch.cat([self.supports, z])
            self.labels = torch.cat([self.labels, yhat])
            self.ent = torch.cat([self.ent, ent])

        supports, labels = self.select_supports()
        if normalize_weights:
            supports = torch.nn.functional.normalize(supports, dim=1)
            weights = supports.T @ (labels)
            weights = torch.nn.functional.normalize(weights, dim=0)

        else:
            weights = supports.T @ (labels)
            # weights = self.classifier.weight.T

        # Compute distances to prototypes
        distances = torch.cdist(z, weights.T)  # Shape: (batch_size, num_classes)
        min_distances, _ = distances.min(dim=1)  # Minimum distance to any class prototype

        # Return distances if requested
        if return_uncertainty:
            return z @ weights, min_distances
        else:
            return z @ weights

    def select_supports(self):
        ent_s = self.ent
        y_hat = self.labels.argmax(dim=1).long()
        filter_K = self.filter_K
        if filter_K == -1:
            indices = torch.LongTensor(list(range(len(ent_s))))

        indices = []
        indices1 = torch.LongTensor(list(range(len(ent_s))))
        for i in range(self.num_classes):
            _, indices2 = torch.sort(ent_s[y_hat == i])
            indices.append(indices1[y_hat == i][indices2][:filter_K])
        indices = torch.cat(indices)

        self.supports = self.supports[indices]
        self.labels = self.labels[indices]
        self.ent = self.ent[indices]

        return self.supports, self.labels

    def predict(self, x, adapt=False):
        return self(x, adapt)

    def reset(self):
        self.supports = self.warmup_supports.data
        self.labels = self.warmup_labels.data
        self.ent = self.warmup_ent.data

    def split_model(self):
        # pdb.set_trace()

        if isinstance(self.model, ArticleNetwork):
            feature_extractor = self.model.featurizer
            classifier_current_weights = self.model.classifier.weight
            classifier = self.model.classifier

        elif isinstance(self.model, Transformer):
            feature_extractor = TransformerFeatureExtractor(self.model)
            classifier_current_weights = self.model.fc.weight
            classifier = self.model.fc

        # ImageNetV2
        elif isinstance(self.model, nn.Sequential) and self.model.model:
            _, eval_nodes = get_graph_node_names(self.model)
            feature_extractor = create_feature_extractor(
                self.model, return_nodes={eval_nodes[-2]: "before_classifier"}
            )
            classifier_current_weights = self.model.model.fc.weight
            classifier = self.model.model.fc

        elif isinstance(self.model, ResNetModel):
            # pdb.set_trace()
            _, eval_nodes = get_graph_node_names(self.model)
            feature_extractor = create_feature_extractor(
                self.model, return_nodes={eval_nodes[-2]: "before_classifier"}
            )
            classifier_current_weights = self.model.base_model.fc.weight
            classifier = self.model.base_model.fc

        elif isinstance(self.model, VisionTransformer):
            feature_extractor = self.model.forward_features
            classifier_current_weights = self.model.head.weight
            classifier = self.model.head

        else:
            _, eval_nodes = get_graph_node_names(self.model)
            feature_extractor = create_feature_extractor(
                self.model, return_nodes={eval_nodes[-2]: "before_classifier"}
            )

            if "network" in eval_nodes[-1]:
                assert isinstance(self.model.network, nn.Sequential)
                attr, number = eval_nodes[-1].split(".")
                classifier_current_weights = getattr(self.model.network, number).weight
                classifier = getattr(self.model.network, number)
            else:
                classifier_current_weights = getattr(self.model, eval_nodes[-1]).weight
                classifier = getattr(self.model, eval_nodes[-1])

        # classifier_current_weights = nn.Parameter(nn.functional.normalize(classifier_current_weights, p=2, dim=1))

        return feature_extractor, classifier_current_weights, classifier


@torch.jit.script
def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    """Entropy of softmax distribution from logits."""
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)
