"""Mask-aware token embeddings for Selection-first V2; optional train dependency."""
import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from sts2_env.gym_env.observation_v2 import MANIFEST


class SelectionFeatures(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=256):
        super().__init__(observation_space, features_dim)
        self.card_embedding = nn.Embedding(len(MANIFEST["card_names"])+2, 16, padding_idx=0)
        self.pile_embedding = nn.Embedding(len(MANIFEST["source_piles"]), 4, padding_idx=0)
        self.candidate_net = nn.Sequential(nn.Linear(26,32),nn.ReLU())
        # Preserve index information for action i+1; pooling alone loses it.
        self.fusion = nn.Sequential(nn.Linear(237+22+8+114*32,features_dim),nn.ReLU())

    def forward(self, obs):
        c = obs["selection_candidates"]
        numeric = c[:,:,[0,2,3,4,6,7]].clone()
        numeric[:,:,4:] /= 10.0
        tokens = torch.cat((self.card_embedding(c[:,:,1].long()),
                            self.pile_embedding(c[:,:,5].long()),numeric),dim=-1)
        candidates = self.candidate_net(tokens) * c[:,:,0:1]
        header = obs["selection_header"].clone()
        header[:,16:19] /= 114.0
        header[:,20:] /= 114.0
        return self.fusion(torch.cat((obs["legacy"],header,obs["capacity_status"],
                                      candidates.flatten(1)),dim=1))
