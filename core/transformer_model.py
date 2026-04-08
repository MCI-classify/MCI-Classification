import math

import torch
import torch.nn as nn

PROJ_LENGTH = 32
TRANSFORMER_FEEDFORWARD_EMBEDDING_SIZE = 32
ATTENTION_HEADS = 4
TRANSFORMER_LAYER_NUM = 2
PATCH_SIZE = 20
NUM_CHANNELS = 62


class PatchEmbed(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(NUM_CHANNELS * PATCH_SIZE, PROJ_LENGTH)

    def forward(self, inputs):
        patches = inputs.unfold(2, PATCH_SIZE, PATCH_SIZE)
        patches = patches.transpose(1, 2)
        patches = torch.flatten(patches, 2, 3)
        return self.proj(patches)


class PositionEmbs(nn.Module):
    def __init__(self, d_model=PROJ_LENGTH, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :].requires_grad_(False)


class Encoder(nn.Module):
    def __init__(
        self,
        d_model=PROJ_LENGTH,
        n_heads=ATTENTION_HEADS,
        dim_feedforward=TRANSFORMER_FEEDFORWARD_EMBEDDING_SIZE,
        num_layers=TRANSFORMER_LAYER_NUM,
    ):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x):
        return self.encoder(x).mean(dim=1)


class MLP(nn.Module):
    def __init__(self, d_model=PROJ_LENGTH, output_dim=2):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_model)
        self.fc2 = nn.Linear(d_model, output_dim)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return self.fc2(x)


class TransformerModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = PatchEmbed()
        self.positional_encoding = PositionEmbs()
        self.encoder = Encoder()
        self.mlp = MLP()

    def forward(self, inputs):
        embedding = self.patch_embed(inputs)
        encoder_embedding = self.encoder(embedding)
        return self.mlp(encoder_embedding)
