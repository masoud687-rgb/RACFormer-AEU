import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScaleCNN(nn.Module):

    def __init__(self, in_channels=2, channels=64, d_model=128):
        super().__init__()

        # Parallel convolution branches
        self.branch3 = nn.Sequential(
            nn.Conv1d(in_channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(channels),
            nn.GELU()
        )

        self.branch5 = nn.Sequential(
            nn.Conv1d(in_channels, channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(channels),
            nn.GELU()
        )

        self.branch7 = nn.Sequential(
            nn.Conv1d(in_channels, channels, kernel_size=7, padding=3),
            nn.BatchNorm1d(channels),
            nn.GELU()
        )

        self.projection = nn.Sequential(
            nn.Conv1d(channels * 3, d_model, kernel_size=1),
            nn.BatchNorm1d(d_model),
            nn.GELU()
        )

    def forward(self, x):
        f3 = self.branch3(x)
        f5 = self.branch5(x)
        f7 = self.branch7(x)
        local_features = torch.cat([f3, f5, f7], dim=1)
        local_features = self.projection(local_features)
        return local_features.transpose(1, 2)


class RACFormer(nn.Module):

    def __init__(
        self,
        num_classes=11,
        sequence_length=128,
        d_model=128,
        num_heads=4,
        num_layers=2,
        ff_dim=256,
        dropout=0.2
    ):
        super().__init__()

        self.sequence_length = sequence_length
        self.d_model = d_model

        self.cnn = MultiScaleCNN(
            in_channels=2,
            channels=64,
            d_model=d_model
        )

        self.position_embedding = nn.Parameter(
            torch.zeros(1, sequence_length, d_model)
        )
        nn.init.trunc_normal_(self.position_embedding, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )
        self.transformer_norm = nn.LayerNorm(d_model)

        self.quality_head = nn.Sequential(
            nn.Linear(d_model * 2, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Tanh()
        )

        self.fusion_gate = nn.Sequential(
            nn.Linear(d_model * 2 + 1, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.Sigmoid()
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        local_features = self.cnn(x)
        transformer_input = local_features + self.position_embedding
        global_features = self.transformer(transformer_input)
        global_features = self.transformer_norm(global_features)

        local_pool = local_features.mean(dim=1)
        global_pool = global_features.mean(dim=1)
        quality_input = torch.cat([local_pool, global_pool], dim=1)

        snr_normalized = self.quality_head(quality_input)
        snr_prediction = 4.0 + 14.0 * snr_normalized

        quality_sequence = snr_normalized.unsqueeze(1).expand(
            -1, self.sequence_length, -1
        )
        gate_input = torch.cat(
            [local_features, global_features, quality_sequence],
            dim=-1
        )
        alpha = self.fusion_gate(gate_input)
        fused_features = (
            alpha * local_features
            + (1.0 - alpha) * global_features
        )

        pooled_features = fused_features.mean(dim=1)
        logits = self.classifier(pooled_features)
        return logits, snr_prediction.squeeze(-1)
