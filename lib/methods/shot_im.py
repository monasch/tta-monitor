from copy import deepcopy

import torch
import torch.nn as nn
import torch.jit
import torch.nn.functional as F
from torchvision.models.feature_extraction import get_graph_node_names
from torchvision.models.feature_extraction import create_feature_extractor

from timm.models.vision_transformer import VisionTransformer

from lib.models.TransformerFeatureExtractor import TransformerFeatureExtractor
from lib.models.ResNet import ResNetModel

from wildtime.networks.article import ArticleNetwork
from wildtime.networks.fmow import FMoWNetwork
from wildtime.networks.yearbook import YearbookNetwork
from wildtime.networks.mimic import Transformer

# This code is adapted from LAME implementation of shot:
# https://github.com/fiveai/LAME/blob/master/src/adaptation/shot.py
# Check https://github.com/fiveai/LAME/tree/master/configs/method/default for optimal parameters for tent,shot,adabn,lame
class SHOTIM(nn.Module):
    """
    SHOTIM method from https://arxiv.org/abs/2002.08546
    """
    def __init__(self, model, args):
        super().__init__() 

        self.model, self.optimizer = self.prepare_shot_model_and_optimizer(model, args)
        self.steps = args.OPTIM.STEPS #Modify this based on optimal parameters
        self.episodic = False # Put true to reset parameters to original ones each forward

        self.BETA = args.SHOT.BETA
        # note: if the model is never reset, like for continual adaptation,
        # then skipping the state copy would save memory
        #if self.episodic:
        self.model_state, self.optimizer_state = \
                copy_model_and_optimizer(self.model, self.optimizer)
        
        self.feature_extractor, self.classifier_current_weights = self.split_model()


    def forward(self, x):
        if self.episodic:
            self.reset()

        for _ in range(self.steps):
            outputs = self.forward_and_adapt(x, self.model, self.optimizer)

        return outputs

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer,
                                 self.model_state, self.optimizer_state)

    def reset_steps(self, new_steps):
        self.steps = new_steps

    def prepare_shot_model_and_optimizer(self, model, args):
        model = self.configure_model(model, args.SHOT.update_bn_only)
        params, _ = self.collect_params(model)
        # LR and Momentum Optimal for SHOT and SHOT-IM harcoded here
        optimizer = torch.optim.SGD(params, lr=args.OPTIM.LR, momentum=args.OPTIM.MOMENTUM)
        return model, optimizer


    @torch.enable_grad()  # ensure grads in possible no grad context for testing
    def forward_and_adapt(self, x, model, optimizer):
        """Forward and adapt model on batch of data.
        Measure entropy of the model prediction, take gradients, and update params.
        """
        
        if self.BETA:
            outputs = model(x)
        else:
            outputs = model(x)

        softmax_out = outputs.softmax(1)
        msoftmax = softmax_out.mean(0)

        # SHOT-IM
        l_ent = - (softmax_out * torch.log(softmax_out + 1e-5)).sum(-1).mean(0)
        l_div =  (msoftmax * torch.log(msoftmax + 1e-5)).sum(-1)
        
        loss = l_ent + l_div
            
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        return outputs


    def collect_params(self, model):
        """Collect the affine scale + shift parameters from batch norms.
        Walk the model's modules and collect all batch normalization parameters.
        Return the parameters and their names.
        Note: other choices of parameterization are possible!
        """
        params = []
        names = []
        for nm, m in model.named_modules():
            if isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
                for np, p in m.named_parameters():
                    if np in ['weight', 'bias']:  # weight is scale, bias is shift
                        params.append(p)
                        names.append(f"{nm}.{np}")
        return params, names


    def configure_model(self, model, update_bn_only=True):
        """Configure model for use with tent."""
        # train mode, because shot optimizes the model to minimize entropy
        # SHOT updates all parameters of the feature extractor, excluding the last FC layers
        # Original SHOT implementation
        if not update_bn_only:
            model.train()
            # is this needed? review later
            model.requires_grad_(True)
            # Freeze FC layers
            for m in model.modules():
                if isinstance(m, nn.Linear):
                    m.requires_grad_(False)
                    
        else:
            # In case we want shot to update only the BN layers
            # disable grad, to (re-)enable only what tent updates (originally not used by shot but other papers use it when using shot)
            model.requires_grad_(False)
            # configure norm for tent updates: enable grad + force batch statisics
            for m in model.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.requires_grad_(True)
                    # force use of batch stats in train and eval modes
                    m.track_running_stats = False
                    m.running_mean = None
                    m.running_var = None
                # added to use with ViT
                if isinstance(m, nn.LayerNorm):
                    m.requires_grad_(True)
        return model
    
    def split_model(self):
        
        if isinstance(self.model, ArticleNetwork):
            feature_extractor = self.model.featurizer
            classifier_current_weights = self.model.classifier.weight
        
        elif isinstance(self.model, Transformer):
            feature_extractor = TransformerFeatureExtractor(self.model)
            classifier_current_weights = self.model.fc.weight
        
        # ImageNetV2
        elif isinstance(self.model, nn.Sequential) and self.model.model:
            _, eval_nodes = get_graph_node_names(self.model)
            feature_extractor = create_feature_extractor(self.model, return_nodes={eval_nodes[-2]: 'before_classifier'})
            classifier_current_weights = self.model.model.fc.weight
  
        elif isinstance(self.model, ResNetModel):
            #pdb.set_trace()
            _, eval_nodes = get_graph_node_names(self.model)
            feature_extractor = create_feature_extractor(self.model, return_nodes={eval_nodes[-2]: 'before_classifier'})
            classifier_current_weights = self.model.base_model.fc.weight
        
        elif isinstance(self.model, VisionTransformer):
            feature_extractor = self.model.forward_features
            classifier_current_weights = self.model.head.weight

        else: 
            _, eval_nodes = get_graph_node_names(self.model)
            feature_extractor = create_feature_extractor(self.model, return_nodes={eval_nodes[-2]: 'before_classifier'})

            if 'network' in eval_nodes[-1]:
                assert isinstance(self.model.network, nn.Sequential)
                attr, number = eval_nodes[-1].split('.')
                classifier_current_weights = getattr(self.model.network, number).weight
            else:
                classifier_current_weights = getattr(self.model, eval_nodes[-1]).weight

        #classifier_current_weights = nn.Parameter(nn.functional.normalize(classifier_current_weights, p=2, dim=1))

        return feature_extractor, classifier_current_weights

def copy_model_and_optimizer(model, optimizer):
    """Copy the model and optimizer states for resetting after adaptation."""
    model_state = deepcopy(model.state_dict())
    optimizer_state = deepcopy(optimizer.state_dict())
    return model_state, optimizer_state


def load_model_and_optimizer(model, optimizer, model_state, optimizer_state):
    """Restore the model and optimizer states from copies."""
    model.load_state_dict(model_state, strict=True)
    optimizer.load_state_dict(optimizer_state)