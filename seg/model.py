import torch.nn as nn

from .labels import N_CLASSES


# --arch로 고를 수 있는 모델
ARCHS = ("effdet_seg", "fast_scnn", "bisenetv1", "pidnet_s")

# 이름 / 사전학습 가중치 설명 (로그용)
ARCH_INFO = {
    "effdet_seg": "EfficientDet-Seg (EfficientNet-B0 ImageNet backbone)",
    "fast_scnn": "Fast-SCNN (from scratch, 원 논문과 동일하게 사전학습 없음)",
    "bisenetv1": "BiSeNetV1 (ResNet-18 ImageNet backbone)",
    "pidnet_s": "PIDNet-S (ImageNet pretrained, pretrained_models/PIDNet_S_ImageNet.pth.tar)",
}

PIDNET_S_PRETRAINED = "pretrained_models/PIDNet_S_ImageNet.pth.tar"


def build_model(mcfg, img_size: int, n_classes: int = N_CLASSES) -> nn.Module:
    """
    mcfg.arch에 따라 모델 생성. 모든 모델은 (B, 3, H, W) → (B, n_classes, H, W) logits.

    mcfg.backbone_pretrained:
        True  → ImageNet 사전학습 가중치 로드 (학습 시작 시)
        False → 로드 안 함 (evaluate.py / export_onnx.py: 체크포인트로 덮어쓰므로)
        fast_scnn은 사전학습 가중치가 없어서 무시
    """
    
    arch = mcfg.arch
    pretrained = mcfg.backbone_pretrained

    if arch == "effdet_seg":
        from models.efficientdet_seg import EfficientDetSegConfig, EfficientDetSemanticSeg

        cfg = EfficientDetSegConfig(
            backbone_name=mcfg.backbone_name,
            backbone_pretrained=pretrained,
            input_size=img_size,

            W_bifpn=mcfg.W_bifpn,
            D_bifpn=mcfg.D_bifpn,

            W_class=mcfg.W_class,
            D_class=mcfg.D_class,

            n_classes=n_classes,
        )
        return EfficientDetSemanticSeg(cfg)

    if arch == "fast_scnn":
        from models.fast_scnn import FastSCNN

        if img_size % 256:  # PyramidPooling bins (1,2,4,8): 1/32 특징맵이 8의 배수여야 ONNX 변환 가능
            raise ValueError(f"fast_scnn은 img_size가 256의 배수여야 함 (현재 {img_size})")
        return FastSCNN(num_classes=n_classes)

    if arch == "bisenetv1":
        from models.bisenetv1 import BiSeNetV1

        return BiSeNetV1(n_classes=n_classes, pretrained=pretrained)

    if arch == "pidnet_s":
        from models.pidnet import pidnet_s

        return pidnet_s(num_classes=n_classes, pretrained=PIDNET_S_PRETRAINED if pretrained else "")

    raise ValueError(f"알 수 없는 arch: {arch} (가능: {', '.join(ARCHS)})")


def model_tag(mcfg) -> str:
    """run 이름 / 로그에 쓸 짧은 설명"""
    if mcfg.arch == "effdet_seg":
        return f"effdet_seg_{mcfg.W_bifpn}_{mcfg.D_bifpn}_{mcfg.W_class}_{mcfg.D_class}"
    return mcfg.arch
