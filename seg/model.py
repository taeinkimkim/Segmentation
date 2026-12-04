from models.efficientdet_seg import EfficientDetSegConfig, EfficientDetSemanticSeg

from .labels import N_CLASSES


def build_model(mcfg, img_size: int, n_classes: int = N_CLASSES) -> EfficientDetSemanticSeg:
    cfg = EfficientDetSegConfig(
        backbone_name=mcfg.backbone_name,
        backbone_pretrained=mcfg.backbone_pretrained,
        input_size=img_size,

        W_bifpn=mcfg.W_bifpn,
        D_bifpn=mcfg.D_bifpn,

        W_class=mcfg.W_class,
        D_class=mcfg.D_class,

        n_classes=n_classes,
    )

    return EfficientDetSemanticSeg(cfg)
