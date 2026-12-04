import numpy as np

# 원본 22개 클래스별 마스크 색상 (RGB)
RAW_LABELS = {
    "background": [0, 0, 0],
    "sidewalk_blocks": [0, 0, 255],
    "sidewalk_cement": [217, 217, 217],
    "sidewalk_urethane": [198, 89, 17],
    "sidewalk_asphalt": [128, 128, 128],
    "sidewalk_soil_stone": [255, 230, 153],
    "sidewalk_damaged": [55, 86, 35],
    "sidewalk_other": [110, 168, 70],
    "braille_guiding_block_normal": [255, 255, 0],
    "braille_guiding_block_damaged": [128, 96, 0],
    "roadway_normal": [255, 128, 255],
    "roadway_crosswalk": [255, 0, 255],
    "alley_normal": [230, 170, 255],
    "alley_crosswalk": [208, 88, 255],
    "alley_speed_bump": [138, 60, 200],
    "alley_damaged": [88, 38, 128],
    "bike_lane_normal": [255, 155, 155],
    "caution_zone_stairs": [255, 192, 0],
    "caution_zone_manhole": [255, 0, 0],
    "caution_zone_tree_zone": [0, 255, 0],
    "caution_zone_grating": [255, 128, 0],
    "caution_zone_repair_zone": [105, 105, 255],
}

# 통합 그룹 정의 (8개 클래스)
MERGED_CLASSES = {
    0: ["background"],
    1: ["sidewalk_blocks", "sidewalk_cement", "sidewalk_urethane", "sidewalk_asphalt",
        "sidewalk_soil_stone", "sidewalk_damaged", "sidewalk_other"],
    2: ["braille_guiding_block_normal", "braille_guiding_block_damaged"],
    3: ["roadway_normal", "alley_speed_bump"],
    4: ["roadway_crosswalk", "alley_crosswalk"],
    5: ["alley_normal", "alley_damaged"],
    6: ["bike_lane_normal"],
    7: ["caution_zone_stairs", "caution_zone_manhole", "caution_zone_tree_zone",
        "caution_zone_grating", "caution_zone_repair_zone"],
}

GROUP_NAMES = [
    "Background", "Sidewalk", "Braille Block", "Roadway",
    "Crosswalk", "Alley", "Bike Lane", "Caution Zone",
]

COLOR_PALETTE = np.array([
    [0, 0, 0],        # Background (검정)
    [0, 200, 0],      # Sidewalk (초록)
    [255, 255, 0],    # Braille Block (노랑)
    [255, 0, 0],      # Roadway (빨강)
    [0, 0, 255],      # Crosswalk (파랑)
    [255, 140, 0],    # Alley (주황)
    [150, 0, 255],    # Bike Lane (보라)
    [128, 128, 128],  # Caution Zone (회색)
], dtype=np.uint8)

N_CLASSES = len(GROUP_NAMES)
assert N_CLASSES == len(MERGED_CLASSES) == len(COLOR_PALETTE) == 8


def _rgb_key(rgb: np.ndarray) -> np.ndarray:
    """(R, G, B) → 하나의 24bit 정수 (R << 16 | G << 8 | B)"""
    
    rgb = rgb.astype(np.uint32)
    return (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]


class LabelEncoder:
    """원본 RGB 마스크(H, W, 3) → 통합 클래스 인덱스(H, W) 변환"""

    def __init__(self, raw_labels=RAW_LABELS, merged_classes=MERGED_CLASSES):
        self.lut = np.zeros(1 << 24, dtype=np.uint8)

        for cls_idx, names in merged_classes.items():
            for name in names:
                key = _rgb_key(np.array(raw_labels[name]))
                self.lut[key] = cls_idx

    def __call__(self, mask_rgb: np.ndarray) -> np.ndarray:
        return self.lut[_rgb_key(mask_rgb)]

    @staticmethod
    def colorize(class_mask: np.ndarray) -> np.ndarray:
        return COLOR_PALETTE[class_mask]
