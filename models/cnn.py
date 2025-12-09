import torch
import torch.nn as nn

class CNN_ASR(nn.Module):
    def __init__(self, n_feats, n_class, dropout=0.1):
        super(CNN_ASR, self).__init__()
        
        self.conv1 = nn.Sequential(
            nn.Conv1d(n_feats, 256, kernel_size=11, stride=2, padding=5),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Stacked convolutional blocks (similar to Jasper/QuartzNet architecture)
        # Using different kernel sizes and dilations to capture features at different scales
        self.blocks = nn.Sequential(
            self._conv_block(256, 256, kernel_size=11, stride=1, padding=5),
            self._conv_block(256, 256, kernel_size=11, stride=1, padding=5),
            self._conv_block(256, 384, kernel_size=13, stride=1, padding=6),
            self._conv_block(384, 384, kernel_size=13, stride=1, padding=6),
            self._conv_block(384, 512, kernel_size=17, stride=1, padding=8),
            self._conv_block(512, 512, kernel_size=17, stride=1, padding=8),
            self._conv_block(512, 640, kernel_size=21, stride=1, padding=10),
            self._conv_block(640, 640, kernel_size=21, stride=1, padding=10),
        )
        
        # Final classification layer
        self.conv_final = nn.Sequential(
            nn.Conv1d(640, 896, kernel_size=1, stride=1),
            nn.BatchNorm1d(896),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(896, n_class, kernel_size=1, stride=1)
        )

    def _conv_block(self, in_channels, out_channels, kernel_size, stride, padding):
        return nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

    def forward(self, x):
        # x shape: (batch, n_feats, time)
        x = self.conv1(x)
        x = self.blocks(x)
        x = self.conv_final(x)
        
        # Adjust output shape to (time, batch, n_class) to be compatible with CTC Loss
        x = x.permute(2, 0, 1) 
        return x