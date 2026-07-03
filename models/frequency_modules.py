"""
频域增强模块
包含两个创新点：
1. 频域多尺度特征融合 (Frequency-Domain Multi-Scale Feature Fusion, FMSFF)
2. 频域对比学习 (Frequency-Domain Contrastive Learning, FDCL)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.fft import fft2, fftshift, ifft2, ifftshift


class FrequencyDomainTransform(nn.Module):
    """频域变换模块"""
    
    def __init__(self):
        super().__init__()
    
    def forward(self, x):
        """
        将输入特征图转换到频域
        Args:
            x: [B, C, H, W] 输入特征图
        Returns:
            freq: [B, C, H, W] 频域特征（复数）
            magnitude: [B, C, H, W] 幅度谱
            phase: [B, C, H, W] 相位谱
        """
        # 转换为复数形式进行FFT
        freq = fft2(x)
        freq_shifted = fftshift(freq, dim=(-2, -1))
        
        # 计算幅度谱和相位谱
        magnitude = torch.abs(freq_shifted)
        phase = torch.angle(freq_shifted)
        
        return freq_shifted, magnitude, phase
    
    def inverse(self, magnitude, phase):
        """
        从幅度谱和相位谱重构空间域特征
        Args:
            magnitude: [B, C, H, W] 幅度谱
            phase: [B, C, H, W] 相位谱
        Returns:
            spatial: [B, C, H, W] 空间域特征
        """
        # 从幅度和相位重构复数
        freq_shifted = magnitude * torch.exp(1j * phase)
        freq = ifftshift(freq_shifted, dim=(-2, -1))
        spatial = ifft2(freq).real
        
        return spatial


class AdaptiveFrequencyFusion(nn.Module):
    """自适应频域融合模块"""
    
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.channels = channels
        self.reduction = reduction
        
        # 自适应权重学习
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )
        
    def forward(self, features):
        """
        Args:
            features: list of [B, C, H, W] 多个尺度的特征
        Returns:
            fused: [B, C, H, W] 融合后的特征
        """
        # 对所有特征进行上采样到最大尺寸
        max_h, max_w = features[0].shape[-2:]
        upsampled_features = []
        
        for feat in features:
            if feat.shape[-2:] != (max_h, max_w):
                feat = F.interpolate(feat, size=(max_h, max_w), mode='bilinear', align_corners=False)
            upsampled_features.append(feat)
        
        # 拼接所有特征
        concat_feat = torch.stack(upsampled_features, dim=1)  # [B, N, C, H, W]
        
        # 计算自适应权重
        avg_pool = self.global_pool(concat_feat.mean(dim=1))  # [B, C, 1, 1]
        avg_pool = avg_pool.squeeze(-1).squeeze(-1)  # [B, C]
        weights = self.fc(avg_pool)  # [B, C]
        weights = weights.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)  # [B, C, 1, 1, 1]
        
        # 加权融合
        weighted_feat = (concat_feat * weights).sum(dim=1)  # [B, C, H, W]
        
        return weighted_feat


class FMSFF(nn.Module):
    """
    创新点1: 频域多尺度特征融合 (Frequency-Domain Multi-Scale Feature Fusion)
    
    解决的问题：
    - 挑战1: 皮肤病病灶在不同尺度下表现差异大，传统空间域多尺度融合难以捕捉频域特征
    - 创新点: 在频域进行多尺度特征提取和融合，更好地保留不同频率成分的特征信息
    """
    
    def __init__(self, channels, scales=[1, 2, 4], fusion_method='adaptive'):
        super().__init__()
        self.channels = channels
        self.scales = scales
        self.fusion_method = fusion_method
        self.freq_transform = FrequencyDomainTransform()
        
        # 多尺度频域特征提取
        self.scale_conv_layers = nn.ModuleList()
        for scale in scales:
            # 每个尺度使用不同的卷积核来提取频域特征
            kernel_size = 3 + 2 * (scale - 1)
            padding = kernel_size // 2
            conv = nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size, padding=padding, groups=channels),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True)
            )
            self.scale_conv_layers.append(conv)
        
        # 频域融合模块
        if fusion_method == 'adaptive':
            self.fusion = AdaptiveFrequencyFusion(channels)
        elif fusion_method == 'weighted':
            self.fusion_weights = nn.Parameter(torch.ones(len(scales)) / len(scales))
        else:
            # attention-based fusion
            self.attention = nn.Sequential(
                nn.Conv2d(channels * len(scales), channels, 1),
                nn.Sigmoid()
            )
            self.fusion_conv = nn.Conv2d(channels * len(scales), channels, 1)
        
        # 频域到空间域的转换层
        self.output_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x):
        """
        Args:
            x: [B, C, H, W] 输入特征图
        Returns:
            output: [B, C, H, W] 融合后的特征
        """
        B, C, H, W = x.shape
        scale_features = []
        
        # 对每个尺度进行频域处理
        for i, scale in enumerate(self.scales):
            # 空间域多尺度下采样
            if scale > 1:
                scale_h, scale_w = H // scale, W // scale
                x_scale = F.interpolate(x, size=(scale_h, scale_w), mode='bilinear', align_corners=False)
            else:
                x_scale = x
            
            # 转换到频域
            freq_shifted, magnitude, phase = self.freq_transform(x_scale)
            
            # 在频域进行特征提取（对幅度谱进行处理）
            magnitude_processed = self.scale_conv_layers[i](magnitude)
            
            # 保持相位不变，更新幅度谱
            freq_updated = magnitude_processed * torch.exp(1j * phase)
            
            # 转换回空间域
            freq_unshifted = ifftshift(freq_updated, dim=(-2, -1))
            spatial_reconstructed = ifft2(freq_unshifted).real
            
            # 上采样到原始尺寸
            if scale > 1:
                spatial_reconstructed = F.interpolate(
                    spatial_reconstructed, size=(H, W), mode='bilinear', align_corners=False
                )
            
            scale_features.append(spatial_reconstructed)
        
        # 多尺度特征融合
        if self.fusion_method == 'adaptive':
            fused = self.fusion(scale_features)
        elif self.fusion_method == 'weighted':
            weights = F.softmax(self.fusion_weights, dim=0)
            fused = sum(w * feat for w, feat in zip(weights, scale_features))
        else:
            # attention-based
            concat_feat = torch.cat(scale_features, dim=1)
            attention_map = self.attention(concat_feat)
            fused = self.fusion_conv(concat_feat) * attention_map
        
        # 最终输出
        output = self.output_conv(fused)
        
        return output


class FrequencyContrastiveProjection(nn.Module):
    """频域对比学习投影头"""
    
    def __init__(self, input_dim, projection_dim=128):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(input_dim // 2, projection_dim)
        )
    
    def forward(self, x):
        # x: [B, C, H, W]
        B, C, H, W = x.shape
        x = x.view(B, C, -1).mean(dim=-1)  # [B, C] 全局平均池化
        x = self.projection(x)  # [B, projection_dim]
        return F.normalize(x, p=2, dim=1)  # L2归一化


class FDCL(nn.Module):
    """
    创新点2: 频域对比学习 (Frequency-Domain Contrastive Learning)
    
    解决的问题：
    - 挑战2: 皮肤病样本中正负样本不平衡，且缺乏对频域纹理特征的深入挖掘
    - 创新点: 在频域空间进行对比学习，增强模型对皮肤病纹理和频域特征的表示能力
    """
    
    def __init__(self, channels, projection_dim=128, temperature=0.07, use_frequency_augmentation=True):
        super().__init__()
        self.channels = channels
        self.temperature = temperature
        self.use_frequency_augmentation = use_frequency_augmentation
        self.freq_transform = FrequencyDomainTransform()
        
        # 频域特征提取器
        self.frequency_encoder = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
        )
        
        # 投影头
        self.projector = FrequencyContrastiveProjection(channels, projection_dim)
        
        # 频域数据增强（用于生成正样本对）
        self.freq_augmentation = None
        if use_frequency_augmentation:
            self.freq_augmentation = FrequencyAugmentation()
    
    def forward(self, x, return_projection=False):
        """
        Args:
            x: [B, C, H, W] 输入特征
            return_projection: 是否返回投影特征（用于对比学习）
        Returns:
            enhanced: [B, C, H, W] 增强后的特征
            projection: [B, projection_dim] 投影特征（如果return_projection=True）
        """
        # 转换到频域
        freq_shifted, magnitude, phase = self.freq_transform(x)
        
        # 对幅度谱进行编码
        magnitude_encoded = self.frequency_encoder(magnitude)
        
        # 重构频域特征
        freq_updated = magnitude_encoded * torch.exp(1j * phase)
        freq_unshifted = ifftshift(freq_updated, dim=(-2, -1))
        enhanced = ifft2(freq_unshifted).real
        
        # 残差连接
        enhanced = enhanced + x
        
        if return_projection:
            projection = self.projector(enhanced)
            return enhanced, projection
        
        return enhanced
    
    def contrastive_loss(self, z1, z2):
        """
        计算对比学习损失（SimCLR风格）
        Args:
            z1, z2: [B, projection_dim] 两个增强视图的投影特征（已经归一化）
        Returns:
            loss: 对比学习损失
        """
        # 确保归一化
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)
        
        # 合并所有特征
        batch_size = z1.shape[0]
        z = torch.cat([z1, z2], dim=0)  # [2B, projection_dim]
        
        # 计算相似度矩阵
        similarity_matrix = torch.matmul(z, z.T) / self.temperature  # [2B, 2B]
        
        # 创建标签：每个样本的正样本是另一个增强视图
        labels = torch.arange(batch_size, device=z.device)
        labels = torch.cat([labels + batch_size, labels], dim=0)  # [2B]
        
        # 掩码掉自身（对角线）
        mask = torch.eye(2 * batch_size, device=z.device, dtype=torch.bool)
        similarity_matrix = similarity_matrix.masked_fill(mask, float('-inf'))
        
        # 计算交叉熵损失
        loss = F.cross_entropy(similarity_matrix, labels)
        
        return loss


class FrequencyAugmentation(nn.Module):
    """频域数据增强"""
    
    def __init__(self):
        super().__init__()
        self.augmentation_types = ['low_pass', 'high_pass', 'band_pass', 'noise']
    
    def forward(self, magnitude, phase=None, augmentation_type=None):
        """
        对频域特征进行增强
        Args:
            magnitude: [B, C, H, W] 幅度谱
            phase: [B, C, H, W] 相位谱（可选）
            augmentation_type: 增强类型 ('low_pass', 'high_pass', 'band_pass', 'noise')
                               如果为None，随机选择一种
        Returns:
            augmented_magnitude: [B, C, H, W] 增强后的幅度谱
        """
        B, C, H, W = magnitude.shape
        center_h, center_w = H // 2, W // 2
        
        # 如果没有指定增强类型，随机选择
        if augmentation_type is None:
            augmentation_type = self.augmentation_types[
                torch.randint(0, len(self.augmentation_types), (1,)).item()
            ]
        
        # 创建频率掩码
        y = torch.arange(H, device=magnitude.device, dtype=torch.float32) - center_h
        x = torch.arange(W, device=magnitude.device, dtype=torch.float32) - center_w
        Y, X = torch.meshgrid(y, x, indexing='ij')
        R = torch.sqrt(X**2 + Y**2)
        R = R.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
        
        if augmentation_type == 'low_pass':
            # 低通滤波：保留低频成分
            radius = min(H, W) * 0.3
            mask = (R < radius).float()
        elif augmentation_type == 'high_pass':
            # 高通滤波：保留高频成分
            radius = min(H, W) * 0.1
            mask = (R > radius).float()
        elif augmentation_type == 'band_pass':
            # 带通滤波：保留中频成分
            radius_low = min(H, W) * 0.1
            radius_high = min(H, W) * 0.4
            mask = ((R > radius_low) & (R < radius_high)).float()
        else:  # noise
            # 添加高斯噪声
            noise = torch.randn_like(magnitude) * 0.1
            augmented_magnitude = magnitude + noise
            return augmented_magnitude
        
        # 应用掩码
        augmented_magnitude = magnitude * mask + magnitude * (1 - mask) * 0.1
        
        return augmented_magnitude
    
    def apply_to_features(self, features):
        """
        对特征图应用频域增强
        Args:
            features: [B, C, H, W] 输入特征
        Returns:
            augmented_features: [B, C, H, W] 增强后的特征
        """
        from torch.fft import fft2, fftshift, ifft2, ifftshift
        
        # 转换到频域
        freq = fft2(features)
        freq_shifted = fftshift(freq, dim=(-2, -1))
        magnitude = torch.abs(freq_shifted)
        phase = torch.angle(freq_shifted)
        
        # 增强幅度谱
        augmented_magnitude = self.forward(magnitude)
        
        # 重构
        freq_updated = augmented_magnitude * torch.exp(1j * phase)
        freq_unshifted = ifftshift(freq_updated, dim=(-2, -1))
        augmented_features = ifft2(freq_unshifted).real
        
        return augmented_features



