"""Lung disease classification model — shared with notebook and Streamlit app."""
import timm
import torch.nn as nn

MODEL_NAME = "tf_efficientnetv2_l"
NUM_CLASSES = 5
INPUT_SIZE = 384


class LungDiseaseEfficientNetV2L(nn.Module):
    """EfficientNetV2-L backbone with custom medical classifier head."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        model = timm.create_model(MODEL_NAME, pretrained=pretrained)
        num_features = model.num_features
        custom_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
            nn.LayerNorm(num_features),
            nn.Dropout(0.3),
            nn.Linear(num_features, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, NUM_CLASSES),
        )
        model.head = custom_head
        self.model = model

    def forward(self, x):
        return self.model(x)
