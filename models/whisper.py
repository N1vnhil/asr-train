import torch
import torch.nn as nn
import math

class TransformerCTC_ASR(nn.Module):
    def __init__(self, n_feats, n_class, n_layers=4, n_head=4, n_embd=256, dropout=0.1):
        super(TransformerCTC_ASR, self).__init__()
        
        # Stem (similar to OpenAI Whisper)
        # Input: (batch, n_feats, time)
        self.conv1 = nn.Conv1d(n_feats, n_embd, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(n_embd, n_embd, kernel_size=3, stride=2, padding=1)
        self.gelu = nn.GELU()

        # Positional Encoding
        self.register_buffer("positional_embedding", self.sinusoidal_embedding(n_embd, 4096))

        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(d_model=n_embd, nhead=n_head, dim_feedforward=n_embd*4, dropout=dropout, activation="gelu")
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        # Final projection for CTC
        self.classifier = nn.Linear(n_embd, n_class)

    def sinusoidal_embedding(self, n_channels, length):
        pos = torch.arange(length).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, n_channels, 2) * (-math.log(10000.0) / n_channels))
        pe = torch.zeros(length, n_channels)
        pe[:, 0::2] = torch.sin(pos * div_term)
        pe[:, 1::2] = torch.cos(pos * div_term)
        return pe

    def forward(self, x):
        # x: (batch, n_feats, time)
        x = self.gelu(self.conv1(x))
        x = self.gelu(self.conv2(x))
        
        # x: (batch, n_embd, time')
        x = x.permute(2, 0, 1) # (time', batch, n_embd)
        
        # Add positional embedding
        length = x.size(0)
        if length > self.positional_embedding.size(0):
             x = x + self.positional_embedding[:length, :].unsqueeze(1).to(x.device)
        else:
             x = x + self.positional_embedding[:length, :].unsqueeze(1)

        x = self.encoder(x)
        
        # x: (time', batch, n_embd)
        x = self.classifier(x)
        
        # Output: (time', batch, n_class)
        return x

