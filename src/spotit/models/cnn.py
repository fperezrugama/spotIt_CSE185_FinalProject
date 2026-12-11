"""
Custom convolutional neural network for Spot It! symbol classification.

The model receives individual RGB symbol images of size 64 x 64
and produces classification logits for the supported symbol classes.
"""

# Import PyTorch
import torch

# Import neural network modules
import torch.nn as nn


class CustomCNN(nn.Module):
    """
    Custom CNN for individual symbol classification.
    """

    def __init__(self, num_classes=57):
        """
        Initialize the convolutional and fully connected layers.

        Parameters:
            num_classes: Number of supported symbol categories.
        """

        super().__init__()

        # Convolutional block 1
        # Input: 3 x 64 x 64
        # Output: 32 x 32 x 32
        self.conv1 = nn.Conv2d(
            in_channels=3,
            out_channels=32,
            kernel_size=3,
            stride=1,
            padding=1
        )

        # Convolutional block 2
        # Input: 32 x 32 x 32
        # Output: 64 x 16 x 16
        self.conv2 = nn.Conv2d(
            in_channels=32,
            out_channels=64,
            kernel_size=3,
            stride=1,
            padding=1
        )

        # Convolutional block 3
        # Input: 64 x 16 x 16
        # Output: 128 x 8 x 8
        self.conv3 = nn.Conv2d(
            in_channels=64,
            out_channels=128,
            kernel_size=3,
            stride=1,
            padding=1
        )

        # Activation function
        self.relu = nn.ReLU()

        # Max pooling layer
        self.pool = nn.MaxPool2d(
            kernel_size=2,
            stride=2
        )

        # Flatten feature maps into a one-dimensional vector
        self.flatten = nn.Flatten()

        # First fully connected layer
        self.fc1 = nn.Linear(
            in_features=128 * 8 * 8,
            out_features=128
        )

        # Dropout for reducing overfitting
        self.dropout = nn.Dropout(p=0.3)

        # Output classification layer
        self.fc2 = nn.Linear(
            in_features=128,
            out_features=num_classes
        )

    def forward(self, x):
        """
        Perform a forward pass through the CNN.

        Parameters:
            x: Input tensor with shape (batch_size, 3, 64, 64).

        Returns:
            Classification logits with shape
            (batch_size, num_classes).
        """

        # Convolutional block 1
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)

        # Convolutional block 2
        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool(x)

        # Convolutional block 3
        x = self.conv3(x)
        x = self.relu(x)
        x = self.pool(x)

        # Flatten extracted feature maps
        x = self.flatten(x)

        # First fully connected layer
        x = self.fc1(x)
        x = self.relu(x)

        # Apply dropout during training
        x = self.dropout(x)

        # Generate classification logits
        x = self.fc2(x)

        return x
