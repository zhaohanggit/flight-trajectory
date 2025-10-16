import torch
import torch.nn as nn
from layers.RevIN import RevIN

class Model(nn.Module):

    def __init__(self, configs):
        super(Model, self).__init__()

        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.scale = 0.02
        self.revin_layer = RevIN(configs.enc_in, affine=True, subtract_last=False)

        self.embed_size = self.seq_len
        self.hidden_size = configs.hidden_size
        
        self.w = nn.Parameter(self.scale * torch.randn(1, self.embed_size)) # [1,96]

        self.fc = nn.Sequential(
            nn.Linear(self.embed_size, self.hidden_size),
            nn.LeakyReLU(),
            nn.Linear(self.hidden_size, self.pred_len)
        )
        self.complex_weight_high = nn.Parameter(torch.randn(self.embed_size // 2 + 1, 2, dtype=torch.float32) * 0.02)
        self.threshold_param = nn.Parameter(torch.rand(1)) # * 0.5)

    def circular_convolution(self, x, w):
        x_fft = torch.fft.rfft(x, dim=2, norm='ortho') # [32,7,96] -> [32,7,49]. 长度变化原因：fft后长度变为L/2+1
        # freq_mask = self.create_adaptive_high_freq_mask(x_fft)
        # x_masked = x_fft * freq_mask.to(x.device)

        weight_high = torch.view_as_complex(self.complex_weight_high)
        y = x_fft * weight_high
        out = torch.fft.irfft(y, n=self.embed_size, dim=2, norm="ortho")
        
        return out

    def create_adaptive_high_freq_mask(self, x_fft):
        B, _, _ = x_fft.shape

        # Calculate energy in the frequency domain
        energy = torch.abs(x_fft).pow(2).sum(dim=-1)

        # Flatten energy across H and W dimensions and then compute median
        flat_energy = energy.view(B, -1)  # Flattening H and W into a single dimension
        median_energy = flat_energy.median(dim=1, keepdim=True)[0]  # Compute median
        median_energy = median_energy.view(B, 1)  # Reshape to match the original dimensions

        # Normalize energy
        normalized_energy = energy / (median_energy + 1e-6)

        adaptive_mask = ((normalized_energy > self.threshold_param).float() - self.threshold_param).detach() + self.threshold_param
        adaptive_mask = adaptive_mask.unsqueeze(-1)

        return adaptive_mask

    def forward(self, x, x_mark_enc, x_dec, x_mark_dec, mask=None):
        z = x # B, L, D [32,96,7]
        z = self.revin_layer(z, 'norm')
        x = z

        x = x.permute(0, 2, 1) # B, D, L [32,7,96]

        x = self.circular_convolution(x, self.w.to(x.device))  # B, N, D

        x = self.fc(x)
        x = x.permute(0, 2, 1)

        z = x
        z = self.revin_layer(z, 'denorm')
        x = z

        return x