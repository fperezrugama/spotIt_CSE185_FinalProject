"""Resolution-flexible CNN for individual RGB Spot It! symbols."""

import torch.nn as nn


class CustomCNNV2(nn.Module):
    """Classify RGB symbols at 64, 96, or 128 pixels per side."""

    def __init__(self, num_classes=57, dropout=0.3):
        """Set the number of output classes and the dropout probability."""
        super().__init__()

        if isinstance(num_classes, bool) or not isinstance(num_classes, int):
            raise TypeError("num_classes must be an integer.")
        if num_classes < 1:
            raise ValueError("num_classes must be positive.")
        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)):
            raise TypeError("dropout must be a numeric probability.")
        if not 0 <= dropout <= 1:
            raise ValueError("dropout must be between 0 and 1.")

        self.block1 = self._conv_block(3, 32)
        self.block2 = self._conv_block(32, 64)
        self.block3 = self._conv_block(64, 128)

        # Pool each channel to the same 2 x 2 grid at every input resolution.
        self.avg_pool = nn.AdaptiveAvgPool2d((2, 2))
        self.flatten = nn.Flatten()

        # Fewer dense weights limit the capacity to memorize training examples,
        # which may reduce overfitting compared with the original 8 x 8 grid.
        self.fc1 = nn.Linear(128 * 2 * 2, 128)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout)
        self.fc2 = nn.Linear(128, num_classes)

    @staticmethod
    def _conv_block(in_channels, out_channels):
        """Extract features and halve the spatial dimensions."""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
            # Normalize each channel to stabilize activation scales during training.
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x):
        """Map (N, 3, H, W) RGB inputs to (N, num_classes) raw logits."""
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.flatten(self.avg_pool(x))
        x = self.dropout(self.relu(self.fc1(x)))
        # Cross-entropy applies log-softmax internally.
        return self.fc2(x)
