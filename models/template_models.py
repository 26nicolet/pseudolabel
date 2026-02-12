import os, sys
import torch
import torch.nn as nn

from .segmentation import Unet3DSeg
from .energy import ShapeEnergyModel


class TemplateModel(nn.Module):
    '''
    Unified interface for segmentation and energy models

    Arg(s):
        model_type : str
            type of model to instantiate ('segmentation' or 'energy')
        inshape : tuple
            input shape (e.g., (256, 256) for 2D or (256, 256, 256) for 3D)
        num_classes : int
            number of segmentation classes
        nb_unet_features : list or None
            unet features configuration for segmentation model
        patch_size : int
            patch size for energy model
        device : torch.device
            device to run model on
    '''

    def __init__(self,
                 model_type='segmentation',
                 inshape=(256, 256),
                 num_classes=4,
                 nb_unet_features=None,
                 patch_size=16,
                 device=torch.device('cuda')):

        super(TemplateModel, self).__init__()
        self.model_type = model_type
        self.device = device
        
        # Instantiate the appropriate model
        if model_type == 'segmentation':
            self.model = Unet3DSeg(
                numclasses=num_classes,
                inshape=inshape,
                nb_unet_features=nb_unet_features
            )
        elif model_type == 'energy':
            self.model = ShapeEnergyModel(
                inshape=inshape,
                num_classes=num_classes,
                patch_size=patch_size
            )
        else:
            raise ValueError(f'Unsupported model type: {model_type}. Choose "segmentation" or "energy".')
        
        # Move model to device
        self.to(self.device)

    def forward(self, x):
        '''
        Forward pass through the network

        Arg(s):
            x : torch.Tensor[float32]
                Input tensor
                - For segmentation: N x C x H x W (or N x C x H x W x D for 3D)
                - For energy: N x num_classes x H x W (or N x num_classes x H x W x D for 3D)
        Returns:
            torch.Tensor[float32] : network output
                - For segmentation: N x num_classes x H x W (logits)
                - For energy: N x 1 x H' x W' (energy scores)
        '''
        return self.model(x)

    def parameters(self):
        '''
        Returns the list of parameters in the model

        Returns:
            list[torch.Tensor[float32]] : list of parameters
        '''
        return self.model.parameters()

    def named_parameters(self):
        '''
        Returns an iterator over model parameters, yielding both name and parameter

        Returns:
            iterator : iterator over (name, parameter) tuples
        '''
        return self.model.named_parameters()

    def train(self, mode=True):
        '''
        Sets model to training mode
        '''
        super(TemplateModel, self).train(mode)
        return self

    def eval(self):
        '''
        Sets model to evaluation mode
        '''
        super(TemplateModel, self).eval()
        return self

    def to(self, device):
        '''
        Move model to a device

        Arg(s):
            device : torch.device
                device to use
        '''
        self.device = device
        super(TemplateModel, self).to(device)
        return self

    def data_parallel(self):
        '''
        Allows multi-gpu split along batch
        '''
        self.model = nn.DataParallel(self.model)

    def save(self, path):
        '''
        Save model using the LoadableModel interface

        Arg(s):
            path : str
                path to save model checkpoint
        '''
        self.model.save(path)

    def load(self, path, device):
        '''
        Load model using the LoadableModel interface

        Arg(s):
            path : str
                path to model checkpoint
            device : torch.device or str
                device to load model on
        '''
        if self.model_type == 'segmentation':
            self.model = Unet3DSeg.load(path, device)
        elif self.model_type == 'energy':
            self.model = ShapeEnergyModel.load(path, device)
        self.device = device
        # Ensure the loaded model is on the correct device
        self.to(device)
        
    def state_dict(self):
        '''
        Returns the state dictionary of the model

        Returns:
            dict : state dictionary
        '''
        return self.model.state_dict()
    
    def load_state_dict(self, state_dict, strict=True):
        '''
        Loads the state dictionary into the model

        Arg(s):
            state_dict : dict
                state dictionary to load
            strict : bool
                whether to strictly enforce that the keys match
        '''
        self.model.load_state_dict(state_dict, strict=strict)
