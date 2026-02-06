import torch
import torch.nn as nn
from modules import DoubleConv, Down, Up, SelfAttention

class UNet(nn.Module):
    def __init__(self, c_in=1, c_out=1, time_dim=256, device="cpu"):
        super().__init__()
        self.device = device
        self.time_dim = time_dim
        
        # Project the integer 't' into a vector of 256 numbers.
        self.bot1 = DoubleConv(256, 512)
        self.bot2 = DoubleConv(512, 512)
        self.bot3 = DoubleConv(512, 256)
        
        # We use a simple neural network to understand time
        self.time_mlp = nn.Sequential(
            nn.Linear(1, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )

        # Encoder - shrinking
        # 64 -> 128 -> 256 -> 256
        self.inc = DoubleConv(c_in, 64)
        self.down1 = Down(64, 128)
        self.sa1 = SelfAttention(128, 32)
        self.down2 = Down(128, 256)
        self.sa2 = SelfAttention(256, 16)
        self.down3 = Down(256, 256)
        self.sa3 = SelfAttention(256, 8)

        # Decoder - growing
        # 512 -> 256 -> 128 -> 64
        self.up1 = Up(512, 128)
        self.sa4 = SelfAttention(128, 16)
        self.up2 = Up(256, 64)
        self.sa5 = SelfAttention(64, 32)
        self.up3 = Up(128, 64)
        self.sa6 = SelfAttention(64, 64)
        
        # Final output layer (predicts the noise, 1 channel)
        self.outc = nn.Conv2d(64, c_out, kernel_size=1)

    def forward(self, x, t):
        # x: (Batch, Channels, Height, Width)
        # t: (Batch) -> Timesteps for each image

        # Embed the time
        t = t.unsqueeze(-1).type(torch.float) 
        t = self.time_mlp(t) 
        
        # Encoder
        x1 = self.inc(x)        
        x2 = self.down1(x1)    
        x2 = self.sa1(x2)
        x3 = self.down2(x2)    
        x3 = self.sa2(x3)
        x4 = self.down3(x3)  
        x4 = self.sa3(x4)
        
        # Bottleneck
        x4 = self.bot1(x4)
        x4 = self.bot2(x4)
        x4 = self.bot3(x4)
        
        # Add time info to the features
        time_emb = t[:, :, None, None]
        x4 = x4 + time_emb 

        # Decoder skip connections
        x = self.up1(x4, x3)
        x = self.sa4(x)
        x = self.up2(x, x2)
        x = self.sa5(x)
        x = self.up3(x, x1)
        x = self.sa6(x)
        
        output = self.outc(x)
        return output