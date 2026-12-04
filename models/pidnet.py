# ------------------------------------------------------------------------------
# Written by Jiacong Xu (jiacong.xu@tamu.edu)
# https://github.com/XuJiacong/PIDNet/blob/main/models/pidnet.py
#
# 수정 사항
#   - PIDNet-S 설정만 남김 (M/L 분기, DAPPM/Bag 경로 제거)
#   - augment(보조 head: seghead_p, seghead_d) 제거 → 단일 logits 반환
#   - 출력을 입력 해상도로 upsample (원본은 1/8 해상도 출력)
#   - get_seg_model / get_pred_model / 속도 측정 코드 → pidnet_s()로 대체
# ------------------------------------------------------------------------------
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_utils_for_pidnet import BasicBlock, Bottleneck, segmenthead, PAPPM, PagFM, Light_Bag

BatchNorm2d = nn.BatchNorm2d
bn_mom = 0.1
algc = False


class PIDNet(nn.Module):
    """PIDNet-S (m=2, n=3, planes=32, ppm_planes=96, head_planes=128)"""

    def __init__(self, num_classes=8, m=2, n=3, planes=32, ppm_planes=96, head_planes=128):
        super(PIDNet, self).__init__()

        # I Branch
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, planes, kernel_size=3, stride=2, padding=1),
            BatchNorm2d(planes, momentum=bn_mom),
            nn.ReLU(inplace=True),
            nn.Conv2d(planes, planes, kernel_size=3, stride=2, padding=1),
            BatchNorm2d(planes, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )

        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(BasicBlock, planes, planes, m)
        self.layer2 = self._make_layer(BasicBlock, planes, planes * 2, m, stride=2)
        self.layer3 = self._make_layer(BasicBlock, planes * 2, planes * 4, n, stride=2)
        self.layer4 = self._make_layer(BasicBlock, planes * 4, planes * 8, n, stride=2)
        self.layer5 = self._make_layer(Bottleneck, planes * 8, planes * 8, 2, stride=2)

        # P Branch
        self.compression3 = nn.Sequential(
            nn.Conv2d(planes * 4, planes * 2, kernel_size=1, bias=False),
            BatchNorm2d(planes * 2, momentum=bn_mom),
        )
        self.compression4 = nn.Sequential(
            nn.Conv2d(planes * 8, planes * 2, kernel_size=1, bias=False),
            BatchNorm2d(planes * 2, momentum=bn_mom),
        )
        self.pag3 = PagFM(planes * 2, planes)
        self.pag4 = PagFM(planes * 2, planes)

        self.layer3_ = self._make_layer(BasicBlock, planes * 2, planes * 2, m)
        self.layer4_ = self._make_layer(BasicBlock, planes * 2, planes * 2, m)
        self.layer5_ = self._make_layer(Bottleneck, planes * 2, planes * 2, 1)

        # D Branch
        self.layer3_d = self._make_single_layer(BasicBlock, planes * 2, planes)
        self.layer4_d = self._make_layer(Bottleneck, planes, planes, 1)
        self.diff3 = nn.Sequential(
            nn.Conv2d(planes * 4, planes, kernel_size=3, padding=1, bias=False),
            BatchNorm2d(planes, momentum=bn_mom),
        )
        self.diff4 = nn.Sequential(
            nn.Conv2d(planes * 8, planes * 2, kernel_size=3, padding=1, bias=False),
            BatchNorm2d(planes * 2, momentum=bn_mom),
        )
        self.spp = PAPPM(planes * 16, ppm_planes, planes * 4)
        self.dfm = Light_Bag(planes * 4, planes * 4)

        self.layer5_d = self._make_layer(Bottleneck, planes * 2, planes * 2, 1)

        # Prediction Head
        self.final_layer = segmenthead(planes * 4, head_planes, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, inplanes, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion, momentum=bn_mom),
            )

        layers = []
        layers.append(block(inplanes, planes, stride, downsample))
        inplanes = planes * block.expansion
        for i in range(1, blocks):
            if i == (blocks - 1):
                layers.append(block(inplanes, planes, stride=1, no_relu=True))
            else:
                layers.append(block(inplanes, planes, stride=1, no_relu=False))

        return nn.Sequential(*layers)

    def _make_single_layer(self, block, inplanes, planes, stride=1):
        downsample = None
        if stride != 1 or inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion, momentum=bn_mom),
            )

        layer = block(inplanes, planes, stride, downsample, no_relu=True)

        return layer

    def forward(self, x):
        input_size = x.shape[-2:]
        width_output = x.shape[-1] // 8
        height_output = x.shape[-2] // 8

        x = self.conv1(x)
        x = self.layer1(x)
        x = self.relu(self.layer2(self.relu(x)))
        x_ = self.layer3_(x)
        x_d = self.layer3_d(x)

        x = self.relu(self.layer3(x))
        x_ = self.pag3(x_, self.compression3(x))
        x_d = x_d + F.interpolate(
            self.diff3(x),
            size=[height_output, width_output],
            mode='bilinear', align_corners=algc)

        x = self.relu(self.layer4(x))
        x_ = self.layer4_(self.relu(x_))
        x_d = self.layer4_d(self.relu(x_d))

        x_ = self.pag4(x_, self.compression4(x))
        x_d = x_d + F.interpolate(
            self.diff4(x),
            size=[height_output, width_output],
            mode='bilinear', align_corners=algc)

        x_ = self.layer5_(self.relu(x_))
        x_d = self.layer5_d(self.relu(x_d))
        x = F.interpolate(
            self.spp(self.layer5(x)),
            size=[height_output, width_output],
            mode='bilinear', align_corners=algc)

        x_ = self.final_layer(self.dfm(x_, x, x_d))  # (B, num_classes, H/8, W/8)

        # 원본은 loss 계산 시 upsample → 여기서는 모델 출력 자체를 입력 해상도로 맞춤
        x_ = F.interpolate(x_, size=input_size, mode='bilinear', align_corners=algc)
        return x_  # (B, num_classes, H, W) logits


def load_pretrained(model, path):
    state = torch.load(path, map_location='cpu')
    state = state.get('state_dict', state)

    model_dict = model.state_dict()
    matched = {k: v for k, v in state.items() if k in model_dict and v.shape == model_dict[k].shape}

    model_dict.update(matched)
    model.load_state_dict(model_dict)

    logging.info(f'Loaded {len(matched)}/{len(model_dict)} parameters from {path}')
    return model


def pidnet_s(num_classes=8, pretrained='pretrained_models/PIDNet_S_ImageNet.pth.tar'):
    model = PIDNet(num_classes=num_classes)

    if pretrained:
        load_pretrained(model, pretrained)

    return model


if __name__ == '__main__':
    model = pidnet_s(num_classes=8, pretrained='pretrained_models/PIDNet_S_ImageNet.pth.tar')
    model.eval()

    x = torch.randn(2, 3, 512, 512)
    with torch.no_grad():
        print(model(x).shape)  # torch.Size([2, 8, 512, 512])
