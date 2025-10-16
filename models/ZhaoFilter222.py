import torch
import torch.nn as nn
from layers.RevIN import RevIN


# 训练时：应用随机mask，增强模型鲁棒性，防止过拟合
# 推理时：不应用mask，使用完整的频域信息，获得最佳性能


class QueryAdaptiveMasking(nn.Module):
    def __init__(self, dim=1, start_prob=0.1, end_prob=0.5):
        super().__init__()
        self.dim = dim
        self.start_prob = start_prob
        self.end_prob = end_prob
    
    def forward(self, x):
        # self.training 是 nn.Module 的内置属性
        # 训练模式：当调用 model.train() 时，self.training = True
        # 推理模式：当调用 model.eval() 时，self.training = False
        if not self.training:
            return x
        else:
            size = x.shape[self.dim]
            dropout_prob = torch.linspace(self.start_prob, self.end_prob, steps=size, device=x.device).view([-1 if i == self.dim else 1 for i in range(x.dim())])
            mask = torch.bernoulli(1 - dropout_prob).expand_as(x)
            return x * mask


class Model(nn.Module):

    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.scale = 0.02
        self.revin_layer = RevIN(configs.enc_in, affine=True, subtract_last=False)

        self.embed_size = self.seq_len
        self.hidden_size = configs.hidden_size
        
        # 计算FFT后的频域长度
        self.freq_len = self.embed_size // 2 + 1  # rfft输出长度：n/2 + 1 个频段
        self.half = self.freq_len // 2  # 分界点：前半低频，后半高频
        
        # 查询自适应频域mask：对频段（最后一个维度）进行mask
        # 从低频到高频，dropout概率线性递增
        self.freq_mask = QueryAdaptiveMasking(
            dim=2,  # 对freq_len维度进行mask（x_freq的shape是[B, D, freq_len]）
            start_prob=0.1,  # 低频的dropout概率
            end_prob=0.5     # 高频的dropout概率
        )
        
        # 用于变换高频部分的线性层
        high_freq_size = self.freq_len - self.half
        self.high_freq_transform = nn.Sequential(
            nn.Linear(high_freq_size * 2, self.hidden_size),  # *2因为有实部和虚部
            nn.LeakyReLU(),
            nn.Linear(self.hidden_size, high_freq_size * 2)  # 输出实部和虚部
        )

        self.fc = nn.Sequential(
            nn.Linear(self.embed_size, self.hidden_size),
            nn.LeakyReLU(),
            nn.Linear(self.hidden_size, self.pred_len)
        )


    def extract_and_transform_freq(self, x):
        """
        分离高低频，低频作为输入，高频变换后作为因子
        Args:
            x: [B, D, L] 输入时序数据
        Returns:
            low_freq: [B, D, freq_len] 低频部分（作为输入）
            high_freq_factor: [B, freq_len] 高频因子（作为乘法权重）
        """
        B, D, L = x.shape
        
        # 对每个通道进行FFT
        x_freq = torch.fft.rfft(x, dim=2, norm='ortho')  # [B, D, freq_len]
        
        # ===== 应用查询自适应频域mask =====
        # 注意：QueryAdaptiveMasking只在训练时生效，推理时直接返回原值
        x_freq = self.freq_mask(x_freq)  # [B, D, freq_len]
        # ==================================
        
        # 创建低频和高频的mask
        low_freq_mask = torch.zeros(self.freq_len, device=x.device)
        low_freq_mask[:self.half] = 1.0  # 前半部分为低频
        
        high_freq_mask = torch.zeros(self.freq_len, device=x.device)
        high_freq_mask[self.half:] = 1.0  # 后半部分为高频
        
        # 分离低频（全局）和高频（局部影响因子）
        low_freq = x_freq * low_freq_mask  # [B, D, freq_len] 保留低频
        high_freq = x_freq * high_freq_mask  # [B, D, freq_len] 保留高频
        
        # 提取高频部分（后半段）
        high_freq_part = high_freq[:, :, self.half:]  # [B, D, high_freq_size]
        
        # 在通道维度上取平均，得到整体的高频特征
        high_freq_real = high_freq_part.real.mean(dim=1)  # [B, high_freq_size]
        high_freq_imag = high_freq_part.imag.mean(dim=1)  # [B, high_freq_size]
        
        # 拼接实部和虚部
        high_freq_feature = torch.cat([high_freq_real, high_freq_imag], dim=1)  # [B, high_freq_size*2]
        
        # 通过线性变换得到新的高频因子
        transformed_high = self.high_freq_transform(high_freq_feature)  # [B, high_freq_size*2]
        
        # 分离实部和虚部，重构复数
        high_freq_size = self.freq_len - self.half
        real_part = transformed_high[:, :high_freq_size]  # [B, high_freq_size]
        imag_part = transformed_high[:, high_freq_size:]  # [B, high_freq_size]
        
        # 构造完整的高频因子（前半部分为1，后半部分为变换后的值）
        ones_padding = torch.ones(B, self.half, device=x.device)
        real_full = torch.cat([ones_padding, real_part], dim=1)  # [B, freq_len]
        imag_full = torch.cat([torch.zeros(B, self.half, device=x.device), imag_part], dim=1)  # [B, freq_len]
        
        high_freq_factor = torch.complex(real_full, imag_full)  # [B, freq_len]
        
        return low_freq, high_freq_factor


    def circular_convolution(self, low_freq, high_freq_factor):
        """
        使用低频作为输入，高频因子作为乘法权重
        Args:
            low_freq: [B, D, freq_len] 低频输入
            high_freq_factor: [B, freq_len] 高频因子（复数）
        Returns:
            out: [B, D, L] 卷积后的输出
        """
        # high_freq_factor: [B, freq_len] -> [B, 1, freq_len] 以便广播
        factor = high_freq_factor.unsqueeze(1)  # [B, 1, freq_len]
        
        # 低频输入与高频因子相乘
        y = low_freq * factor  # [B, D, freq_len]
        
        # 逆FFT回到时域
        out = torch.fft.irfft(y, n=self.embed_size, dim=2, norm="ortho")  # [B, D, L]
        
        return out


    def forward(self, x, x_mark_enc, x_dec, x_mark_dec, mask=None):
        z = x  # B, L, D [32, 96, 7]
        z = self.revin_layer(z, 'norm')
        x = z

        x = x.permute(0, 2, 1)  # B, D, L [32, 7, 96]

        # 分离低频和高频，低频作为输入，高频变换后作为因子
        # 注意：在extract_and_transform_freq内部会先应用查询自适应频域mask
        low_freq, high_freq_factor = self.extract_and_transform_freq(x)  # [B, D, freq_len], [B, freq_len]

        # 使用低频输入和高频因子进行循环卷积
        x = self.circular_convolution(low_freq, high_freq_factor)  # B, D, L

        x = self.fc(x)  # B, D, pred_len
        x = x.permute(0, 2, 1)  # B, pred_len, D

        z = x
        z = self.revin_layer(z, 'denorm')
        x = z

        return x