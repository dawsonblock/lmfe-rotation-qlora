"""Teacher-free trainable orthogonal transform on the student block outputs."""
import numpy as np
import torch
from torch import nn

class StudentRotator(nn.Module):
    def __init__(self, basis, mean):
        super().__init__()
        self.register_buffer('basis',torch.as_tensor(basis,dtype=torch.float32))
        self.register_buffer('mean',torch.as_tensor(mean,dtype=torch.float32))
        self.skew_parameters=nn.Parameter(torch.zeros((len(basis),len(basis)),dtype=torch.float32))

    def matrix(self):
        skew=(self.skew_parameters-self.skew_parameters.T)*0.5
        identity=torch.eye(len(skew),device=skew.device,dtype=skew.dtype)
        return torch.linalg.solve(identity+skew,identity-skew)

    def forward(self, hidden):
        rotation=self.matrix()
        projected=(hidden.float()-self.mean)@self.basis.T
        delta=projected@(rotation-torch.eye(len(rotation),device=rotation.device))@self.basis
        return hidden+delta.to(hidden.dtype)

    def install(self, model, block=13):
        base=model.get_base_model() if hasattr(model,'get_base_model') else model
        def hook(module,args,out):
            if isinstance(out,tuple):return (self(out[0]),*out[1:])
            return self(out)
        return base.model.layers[block].register_forward_hook(hook)

def from_map(path):
    with np.load(path,allow_pickle=False) as data:
        return StudentRotator(data['recipient_basis'],data['recipient_mean'])
