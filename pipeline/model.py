"""model.py - backbone + optional training-only fat head on the last feature map."""
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class Net(nn.Module):
    def __init__(self, backbone="convnext_t", fat_head=False, pretrained=True, k=4):
        super().__init__()
        self.kind = backbone
        if backbone == "convnext_t":                      # torchvision ConvNeXt-T (V1)
            w = torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
            m = torchvision.models.convnext_tiny(weights=w)
            m.classifier[2] = nn.Linear(m.classifier[2].in_features, k)
            self.features, self.pool, self.cls, c = m.features, m.avgpool, m.classifier, 768
        elif backbone == "convnextv2_t":                   # real ConvNeXt V2 via timm
            import timm
            self.m = timm.create_model("convnextv2_tiny.fcmae_ft_in1k", pretrained=pretrained, num_classes=k)
            c = self.m.num_features
        elif backbone in ("resnet18", "resnet50"):
            ctor = getattr(torchvision.models, backbone)
            wts = ("IMAGENET1K_V1" if pretrained else None)
            m = ctor(weights=wts)
            self.features = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4)
            self.pool = nn.AdaptiveAvgPool2d(1)
            c = m.fc.in_features
            self.cls = nn.Sequential(nn.Flatten(1), nn.Linear(c, k))
        else:
            raise ValueError(backbone)
        self.fat = nn.Conv2d(c, 1, 1) if fat_head else None

    def forward(self, x):
        if self.kind == "convnextv2_t":
            f = self.m.forward_features(x)
            logits = self.m.forward_head(f)
        else:
            f = self.features(x)
            logits = self.cls(self.pool(f))
        fat = None
        if self.fat is not None and self.training:         # fat branch is used for training only
            fat = F.interpolate(self.fat(f), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return logits, fat
