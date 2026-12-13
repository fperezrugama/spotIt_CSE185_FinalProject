
# Import PyTorch neural network module
import torch.nn as nn

# Import ResNet18 and its pretrained weights
from torchvision.models import resnet18, ResNet18_Weights


class SpotItResNet18(nn.Module):
    """
    ResNet18 model for Spot It symbol classification.

    Supports training from scratch, transfer learning,
    and partial fine-tuning.

    Input:
        RGB images with shape (B, 3, 224, 224).

    Output:
        Raw classification logits with shape
        (B, num_classes).
    """

    def __init__(
        self,
        num_classes=57,
        pretrained=False,
        freeze_backbone=False
    ):
        super().__init__()

        # Prevent freezing a randomly initialized backbone.
        if freeze_backbone and not pretrained:
            raise ValueError(
                "Freezing the backbone requires pretrained weights."
            )

        # Select whether to use ImageNet pretrained weights.
        if pretrained:
            weights = ResNet18_Weights.DEFAULT
        else:
            weights = None

        # Initialize the ResNet18 architecture.
        self.model = resnet18(weights=weights)

        # Freeze the pretrained feature extraction layers.
        if freeze_backbone:
            for param in self.model.parameters():
                param.requires_grad = False

        # Get the number of features entering
        # the original classification layer.
        in_features = self.model.fc.in_features

        # Replace the original classification layer
        # with our Spot It classification layer.
        self.model.fc = nn.Linear(
            in_features=in_features,
            out_features=num_classes
        )

        # Apply the appropriate BatchNorm behavior.
        self.train(self.training)

    def unfreeze_last_block(self):
        """
        Unfreeze the final residual stage for partial
        fine-tuning while keeping earlier layers frozen.
        """

        for param in self.model.layer4.parameters():
            param.requires_grad = True

        # Update BatchNorm behavior after unfreezing.
        self.train(self.training)

    def unfreeze_last_two_blocks(self):
        """Train only layer3, layer4, and the classification head."""
        # Reset all flags so the result is independent of earlier stages.
        self.model.requires_grad_(False)
        self.model.layer3.requires_grad_(True)
        self.model.layer4.requires_grad_(True)
        self.model.fc.requires_grad_(True)

        # Refresh frozen BatchNorm behavior without changing the current mode.
        self.train(self.training)

    def train(self, mode=True):
        """
        Keep BatchNorm layers in frozen portions of the
        backbone in evaluation mode during training.
        """

        super().train(mode)

        if mode:
            for module in self.model.modules():

                if isinstance(module, nn.BatchNorm2d):

                    if not any(
                        param.requires_grad
                        for param in module.parameters()
                    ):
                        module.eval()

        return self

    def forward(self, x):
        """
        Perform a forward pass through ResNet18.
        """

        return self.model(x)
