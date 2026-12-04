from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


# -------------------------
# Config
# -------------------------
@dataclass
class EfficientDetSegConfig:
    # Backbone
    backbone_name: str = "efficientnet_b0"
    backbone_pretrained: bool = True

    # Input
    input_size: int = 512  # used for asserts / sanity; model supports dynamic size too.

    # BiFPN (baseline you specified)
    W_bifpn: int = 64
    D_bifpn: int = 3

    # Segmentation head
    W_class: int = 64
    D_class: int = 3

    # Task
    n_classes: int = 2  # you said you'll set this
    activation: str = "silu"

    # Norm
    bn_eps: float = 1e-3
    bn_momentum: float = 0.01

    # BiFPN fusion epsilon
    fusion_eps: float = 1e-4


# -------------------------
# Basic blocks
# -------------------------
def _make_act(name: str) -> nn.Module:
    name = name.lower()
    if name in ["silu", "swish"]:
        return nn.SiLU(inplace=True)
    if name in ["relu"]:
        return nn.ReLU(inplace=True)
    raise ValueError(f"Unsupported activation: {name}")


class ConvBNAct(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        k: int = 1,
        s: int = 1,
        p: Optional[int] = None,
        groups: int = 1,
        act: str = "silu",
        bn_eps: float = 1e-3,
        bn_momentum: float = 0.01,
    ):
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_ch, eps=bn_eps, momentum=bn_momentum)
        self.act = _make_act(act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class DepthwiseSeparableConv(nn.Module):
    """
    EfficientDet BiFPN uses depthwise separable conv for efficiency. :contentReference[oaicite:1]{index=1}
    """
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        k: int = 3,
        s: int = 1,
        act: str = "silu",
        bn_eps: float = 1e-3,
        bn_momentum: float = 0.01,
    ):
        super().__init__()
        p = k // 2
        self.dw = ConvBNAct(
            in_ch, in_ch, k=k, s=s, p=p, groups=in_ch,
            act=act, bn_eps=bn_eps, bn_momentum=bn_momentum
        )
        self.pw = ConvBNAct(
            in_ch, out_ch, k=1, s=1, p=0, groups=1,
            act=act, bn_eps=bn_eps, bn_momentum=bn_momentum
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


# -------------------------
# EfficientNet-B0 backbone feature taps
# -------------------------
def _efficientnet_b0_features(pretrained: bool = True) -> nn.Module:
    # torchvision efficientnet_b0 structure:
    # model.features: [stem, block1, block2, ..., block7, head]
    weights = None
    if pretrained:
        weights = torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1
    model = torchvision.models.efficientnet_b0(weights=weights)
    return model.features


@torch.no_grad()
def _infer_stage_channels_and_strides(
    features: nn.Module,
    input_size: int = 512,
    device: str = "cpu",
) -> List[Tuple[int, int]]:
    """
    Returns list of (channels, stride) for key feature levels we will use as P2..P5.
    We'll select feature maps at strides approximately 4, 8, 16, 32.
    """
    x = torch.zeros(1, 3, input_size, input_size, device=device)
    stride_targets = {4, 8, 16, 32}
    found: Dict[int, Tuple[int, int]] = {}

    cur = x
    for m in features:
        cur = m(cur)
        stride = input_size // cur.shape[-1]
        if stride in stride_targets and stride not in found:
            found[stride] = (cur.shape[1], stride)

    # Ensure we have all required
    missing = sorted(list(stride_targets - set(found.keys())))
    if missing:
        raise RuntimeError(f"Could not find strides {missing} in torchvision EfficientNet features.")

    return [found[4], found[8], found[16], found[32]]


class EfficientNetB0Backbone(nn.Module):
    """
    Produces P2..P5 from EfficientNet-B0 (stride 4,8,16,32),
    then constructs P6/P7 by strided convs (as in many EfficientDet impls).
    EfficientDet detection uses P3..P7; for segmentation variant we keep P2..P7. :contentReference[oaicite:2]{index=2}
    """
    def __init__(self, cfg: EfficientDetSegConfig):
        super().__init__()
        if cfg.backbone_name != "efficientnet_b0":
            raise ValueError("This implementation currently fixes backbone to EfficientNet-B0 as requested.")
        self.features = _efficientnet_b0_features(pretrained=cfg.backbone_pretrained)

        # infer channels
        chs = _infer_stage_channels_and_strides(self.features, input_size=cfg.input_size)
        # (c2,c3,c4,c5)
        self.c2_ch, self.c3_ch, self.c4_ch, self.c5_ch = [c for (c, s) in chs]

        # P6/P7 from P5 after projection (we'll build after projecting to W_bifpn)
        self._cfg = cfg

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        input_h, input_w = x.shape[-2:]
        cur = x
        p2 = p3 = p4 = p5 = None

        for m in self.features:
            cur = m(cur)
            stride = input_h // cur.shape[-1]
            if stride == 4 and p2 is None:
                p2 = cur
            elif stride == 8 and p3 is None:
                p3 = cur
            elif stride == 16 and p4 is None:
                p4 = cur
            elif stride == 32 and p5 is None:
                p5 = cur

        if any(v is None for v in [p2, p3, p4, p5]):
            raise RuntimeError("Backbone did not produce all P2..P5 features as expected.")

        return {"P2": p2, "P3": p3, "P4": p4, "P5": p5}


# -------------------------
# BiFPN fast normalized fusion (EfficientDet)
# -------------------------
class FastNormalizedFusion(nn.Module):
    """
    Fast normalized fusion:
        O = sum_i (w_i * I_i) / (eps + sum_j w_j), with w_i >= 0 via ReLU. :contentReference[oaicite:3]{index=3}
    """
    def __init__(self, n_inputs: int, eps: float = 1e-4):
        super().__init__()
        self.eps = eps
        self.w = nn.Parameter(torch.ones(n_inputs, dtype=torch.float32))

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        if len(inputs) != self.w.numel():
            raise ValueError(f"Expected {self.w.numel()} inputs, got {len(inputs)}")
        w = F.relu(self.w)
        denom = w.sum() + self.eps
        out = 0.0
        for i, t in enumerate(inputs):
            out = out + (w[i] * t)
        return out / denom


def _resize_to(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    return F.interpolate(x, size=ref.shape[-2:], mode="nearest")


class BiFPNLayer(nn.Module):
    """
    One BiFPN layer (top-down + bottom-up) with weighted fusion, depthwise separable conv. :contentReference[oaicite:4]{index=4}
    Levels: P2..P7
    """
    def __init__(self, ch: int, cfg: EfficientDetSegConfig):
        super().__init__()
        act = cfg.activation

        # Top-down fusions (each node has 2 inputs)
        self.fuse_td_p6 = FastNormalizedFusion(2, eps=cfg.fusion_eps)
        self.fuse_td_p5 = FastNormalizedFusion(2, eps=cfg.fusion_eps)
        self.fuse_td_p4 = FastNormalizedFusion(2, eps=cfg.fusion_eps)
        self.fuse_td_p3 = FastNormalizedFusion(2, eps=cfg.fusion_eps)
        self.fuse_td_p2 = FastNormalizedFusion(2, eps=cfg.fusion_eps)

        # Bottom-up fusions (each node has 3 inputs except top)
        self.fuse_bu_p3 = FastNormalizedFusion(3, eps=cfg.fusion_eps)
        self.fuse_bu_p4 = FastNormalizedFusion(3, eps=cfg.fusion_eps)
        self.fuse_bu_p5 = FastNormalizedFusion(3, eps=cfg.fusion_eps)
        self.fuse_bu_p6 = FastNormalizedFusion(3, eps=cfg.fusion_eps)
        self.fuse_bu_p7 = FastNormalizedFusion(2, eps=cfg.fusion_eps)

        # Convs after fusion
        self.conv_p2_td = DepthwiseSeparableConv(ch, ch, act=act, bn_eps=cfg.bn_eps, bn_momentum=cfg.bn_momentum)
        self.conv_p3_td = DepthwiseSeparableConv(ch, ch, act=act, bn_eps=cfg.bn_eps, bn_momentum=cfg.bn_momentum)
        self.conv_p4_td = DepthwiseSeparableConv(ch, ch, act=act, bn_eps=cfg.bn_eps, bn_momentum=cfg.bn_momentum)
        self.conv_p5_td = DepthwiseSeparableConv(ch, ch, act=act, bn_eps=cfg.bn_eps, bn_momentum=cfg.bn_momentum)
        self.conv_p6_td = DepthwiseSeparableConv(ch, ch, act=act, bn_eps=cfg.bn_eps, bn_momentum=cfg.bn_momentum)

        self.conv_p3_out = DepthwiseSeparableConv(ch, ch, act=act, bn_eps=cfg.bn_eps, bn_momentum=cfg.bn_momentum)
        self.conv_p4_out = DepthwiseSeparableConv(ch, ch, act=act, bn_eps=cfg.bn_eps, bn_momentum=cfg.bn_momentum)
        self.conv_p5_out = DepthwiseSeparableConv(ch, ch, act=act, bn_eps=cfg.bn_eps, bn_momentum=cfg.bn_momentum)
        self.conv_p6_out = DepthwiseSeparableConv(ch, ch, act=act, bn_eps=cfg.bn_eps, bn_momentum=cfg.bn_momentum)
        self.conv_p7_out = DepthwiseSeparableConv(ch, ch, act=act, bn_eps=cfg.bn_eps, bn_momentum=cfg.bn_momentum)

        # Downsample ops for bottom-up pathway
        self.down_p2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.down_p3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.down_p4 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.down_p5 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.down_p6 = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, feats: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        p2, p3, p4, p5, p6, p7 = feats["P2"], feats["P3"], feats["P4"], feats["P5"], feats["P6"], feats["P7"]

        # ---- top-down ----
        p6_td = self.conv_p6_td(self.fuse_td_p6([p6, _resize_to(p7, p6)]))
        p5_td = self.conv_p5_td(self.fuse_td_p5([p5, _resize_to(p6_td, p5)]))
        p4_td = self.conv_p4_td(self.fuse_td_p4([p4, _resize_to(p5_td, p4)]))
        p3_td = self.conv_p3_td(self.fuse_td_p3([p3, _resize_to(p4_td, p3)]))
        p2_td = self.conv_p2_td(self.fuse_td_p2([p2, _resize_to(p3_td, p2)]))

        # ---- bottom-up ----
        p3_out = self.conv_p3_out(self.fuse_bu_p3([p3, p3_td, self.down_p2(p2_td)]))
        p4_out = self.conv_p4_out(self.fuse_bu_p4([p4, p4_td, self.down_p3(p3_out)]))
        p5_out = self.conv_p5_out(self.fuse_bu_p5([p5, p5_td, self.down_p4(p4_out)]))
        p6_out = self.conv_p6_out(self.fuse_bu_p6([p6, p6_td, self.down_p5(p5_out)]))
        p7_out = self.conv_p7_out(self.fuse_bu_p7([p7, self.down_p6(p6_out)]))

        return {"P2": p2_td, "P3": p3_out, "P4": p4_out, "P5": p5_out, "P6": p6_out, "P7": p7_out}


class BiFPN(nn.Module):
    def __init__(self, ch: int, depth: int, cfg: EfficientDetSegConfig):
        super().__init__()
        self.layers = nn.ModuleList([BiFPNLayer(ch, cfg) for _ in range(depth)])

    def forward(self, feats: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        for layer in self.layers:
            feats = layer(feats)
        return feats


# -------------------------
# Segmentation head (use ONLY P2)
# -------------------------
class SegHead(nn.Module):
    """
    Per EfficientDet segmentation adaptation: keep P2..P7, but use only P2 for per-pixel classification. :contentReference[oaicite:5]{index=5}
    """
    def __init__(self, in_ch: int, cfg: EfficientDetSegConfig):
        super().__init__()
        act = cfg.activation

        blocks = []
        ch = cfg.W_class
        # project P2 (BiFPN channels) -> W_class
        blocks.append(ConvBNAct(in_ch, ch, k=1, s=1, p=0, act=act, bn_eps=cfg.bn_eps, bn_momentum=cfg.bn_momentum))

        for _ in range(max(cfg.D_class, 1)):
            blocks.append(DepthwiseSeparableConv(ch, ch, k=3, s=1, act=act, bn_eps=cfg.bn_eps, bn_momentum=cfg.bn_momentum))

        self.net = nn.Sequential(*blocks)
        self.classifier = nn.Conv2d(ch, cfg.n_classes, kernel_size=1, stride=1, padding=0)

    def forward(self, p2: torch.Tensor, out_size: Tuple[int, int]) -> torch.Tensor:
        x = self.net(p2)
        x = self.classifier(x)
        x = F.interpolate(x, size=out_size, mode="bilinear", align_corners=False)
        return x


# -------------------------
# Full model
# -------------------------
class EfficientDetSemanticSeg(nn.Module):
    """
    EfficientDet-style semantic segmentation model:
      - EfficientNet-B0 backbone
      - BiFPN over P2..P7 (P6/P7 built by strided convs)
      - output uses ONLY P2 for pixel-wise classification
    """
    def __init__(self, cfg: EfficientDetSegConfig):
        super().__init__()
        self.cfg = cfg

        self.backbone = EfficientNetB0Backbone(cfg)

        # Project backbone P2..P5 to W_bifpn
        self.proj_p2 = ConvBNAct(self.backbone.c2_ch, cfg.W_bifpn, k=1, s=1, p=0,
                                act=cfg.activation, bn_eps=cfg.bn_eps, bn_momentum=cfg.bn_momentum)
        self.proj_p3 = ConvBNAct(self.backbone.c3_ch, cfg.W_bifpn, k=1, s=1, p=0,
                                act=cfg.activation, bn_eps=cfg.bn_eps, bn_momentum=cfg.bn_momentum)
        self.proj_p4 = ConvBNAct(self.backbone.c4_ch, cfg.W_bifpn, k=1, s=1, p=0,
                                act=cfg.activation, bn_eps=cfg.bn_eps, bn_momentum=cfg.bn_momentum)
        self.proj_p5 = ConvBNAct(self.backbone.c5_ch, cfg.W_bifpn, k=1, s=1, p=0,
                                act=cfg.activation, bn_eps=cfg.bn_eps, bn_momentum=cfg.bn_momentum)

        # Build P6/P7 from projected P5
        self.p6 = DepthwiseSeparableConv(cfg.W_bifpn, cfg.W_bifpn, k=3, s=2,
                                        act=cfg.activation, bn_eps=cfg.bn_eps, bn_momentum=cfg.bn_momentum)
        self.p7 = DepthwiseSeparableConv(cfg.W_bifpn, cfg.W_bifpn, k=3, s=2,
                                        act=cfg.activation, bn_eps=cfg.bn_eps, bn_momentum=cfg.bn_momentum)

        # BiFPN (repeat D_bifpn times)
        self.bifpn = BiFPN(ch=cfg.W_bifpn, depth=cfg.D_bifpn, cfg=cfg)

        # Seg head (use P2 only)
        self.seg_head = SegHead(in_ch=cfg.W_bifpn, cfg=cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,3,H,W)
        out_size = (x.shape[-2], x.shape[-1])

        feats = self.backbone(x)
        p2 = self.proj_p2(feats["P2"])
        p3 = self.proj_p3(feats["P3"])
        p4 = self.proj_p4(feats["P4"])
        p5 = self.proj_p5(feats["P5"])

        p6 = self.p6(p5)
        p7 = self.p7(p6)

        pyramid = {"P2": p2, "P3": p3, "P4": p4, "P5": p5, "P6": p6, "P7": p7}
        pyramid = self.bifpn(pyramid)

        logits = self.seg_head(pyramid["P2"], out_size=out_size)  # (B, n_classes, H, W)
        return logits


# -------------------------
# Quick sanity check
# -------------------------
if __name__ == "__main__":
    cfg = EfficientDetSegConfig(
        backbone_name="efficientnet_b0",
        input_size=512,
        W_bifpn=64, D_bifpn=3,
        W_class=64, D_class=3,
        n_classes=2,
    )
    model = EfficientDetSemanticSeg(cfg)
    x = torch.randn(2, 3, 512, 512)
    y = model(x)
    print("logits:", y.shape)  # (2, n_classes, 512, 512)
