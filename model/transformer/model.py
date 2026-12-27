"""model transformer model implementation."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
import math
from model.common.features import weekly_features
from model.common.schedules import _crossings
from model.common.schema import N_STAGES
from model.common.state import _device, _load_state
from model.linear_thermal.model import ocm_rate


class ThermalTransformer(nn.Module):
    def __init__(self,thresholds,n_features):
        super().__init__();d=np.asarray(thresholds);gaps=np.diff(np.r_[0.,d])
        if (gaps<0).any() or (d<=0).any():raise ValueError('Source thermal thresholds must be nondecreasing')
        self.log_demands=nn.Parameter(torch.tensor(np.log(d),dtype=torch.float32))
        self.input=nn.Linear(n_features,32)
        layer=nn.TransformerEncoderLayer(32,4,64,dropout=.1,batch_first=True)
        self.encoder=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.rate=nn.Linear(32,1);nn.init.zeros_(self.rate.weight);nn.init.zeros_(self.rate.bias)
    def demands(self):return torch.cummax(self.log_demands.clamp(-5,12).exp(),dim=0).values
    def progress(self,features,rate,lengths):
        n=features.shape[1];position=torch.arange(n,device=features.device,dtype=features.dtype)[:,None]
        factor=torch.exp(torch.arange(0,32,2,device=features.device)*(-math.log(10000)/32))
        enc=torch.zeros(n,32,device=features.device)
        enc[:,0::2]=torch.sin(position*factor);enc[:,1::2]=torch.cos(position*factor)
        causal=torch.triu(torch.ones(n,n,device=features.device,dtype=torch.bool),diagonal=1)
        pad=torch.arange(n,device=features.device)[None,:]*7>=lengths[:,None]
        hidden=self.encoder(self.input(features)+enc[None],mask=causal,src_key_padding_mask=pad,is_causal=True)
        adjustment=self.rate(hidden).squeeze(2).clamp(-3,3).exp()
        dayix=torch.div(torch.arange(rate.shape[1],device=features.device),7,rounding_mode='floor')
        valid=torch.arange(rate.shape[1],device=features.device)[None,:]<lengths[:,None]
        return torch.where(valid,rate*adjustment[:,dayix],torch.zeros_like(rate)).cumsum(1)


def predict(artifact, raw, lengths, context, units, ids, extensions=False):
    ids = np.asarray(ids, int)
    if not len(ids):
        return np.empty((0, N_STAGES))
    device = _device()
    model = _load_state(ThermalTransformer(artifact['initial'], 23), artifact['state']).to(device).eval()
    answer = []
    for start in range(0, len(ids), 128):
        ii = ids[start:start + 128]
        features = weekly_features(raw[ii])
        features = (features - artifact['normalizer']['mean']) / artifact['normalizer']['scale']
        features = np.concatenate([features, np.zeros((*features.shape[:2], 5), np.float32)], 2)
        rate = ocm_rate(raw[ii, :, :2].mean(2)).astype(np.float32)
        with torch.no_grad():
            p = model.progress(torch.tensor(features, device=device, dtype=torch.float32), torch.tensor(rate, device=device, dtype=torch.float32), torch.tensor(lengths[ii], device=device))
            value, valid = _crossings(p, model.demands(), lengths[ii])
            value = value.cpu().numpy()
            if not extensions:
                value = np.where(valid.cpu().numpy(), value, np.nan)
        answer.append(value)
    return np.concatenate(answer)
