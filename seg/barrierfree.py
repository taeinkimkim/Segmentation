import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from tqdm import tqdm


IMAGE_DIR_PREFIX = "[원천]"
LABEL_DIR_PREFIX = "[라벨]"

KINDS = ("polygon", "rectangle")


# ===================================================================
# 데이터 구조
# ===================================================================
@dataclass
class Annotation:
    """
    라벨 JSON의 annotation 1개

    kind   : "polygon" (세그멘테이션) | "rectangle" (바운딩 박스)
    points : (N, 2) float 좌표. rectangle은 [좌상단, 우하단] 2점으로 정렬해서 저장
    """

    ann_id: str
    kind: str
    category: str
    name: str
    points: np.ndarray

    @property
    def area(self) -> float:
        if self.kind == "rectangle":
            (x1, y1), (x2, y2) = self.points
            return float((x2 - x1) * (y2 - y1))

        x, y = self.points[:, 0], self.points[:, 1]

        return float(0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


@dataclass
class Sample:
    image_path: Path
    label_path: Path
    width: int
    height: int
    annotations: List[Annotation] = field(default_factory=list)

    @property
    def categories(self) -> set:
        return {ann.category for ann in self.annotations}


# ===================================================================
# 라벨 파싱
# ===================================================================
def _parse_annotation(raw: dict, names: Dict[str, str]) -> Annotation:
    kind = raw["id"].rsplit("_", 1)[0]
    points = np.asarray(raw["segmentation"], dtype=np.float32).reshape(-1, 2)

    if kind == "rectangle":
        points = np.stack([points.min(axis=0), points.max(axis=0)])

    return Annotation(
        ann_id=raw["id"],
        kind=kind,
        category=raw["category_id"],
        name=names.get(raw["category_id"], raw["category_id"]),
        points=points,
    )


def load_label(label_path, image_path=None) -> Sample:
    """라벨 JSON 1개 → Sample (category 목록의 한글 이름을 annotation에 붙여 둠)"""

    data = json.loads(Path(label_path).read_text(encoding="utf-8-sig"))

    names = {cat["id"]: cat["name"] for cat in data.get("category", [])}
    # 좌표가 비었거나(rectangle 2점 미만 / polygon 3점 미만) 영역을 만들 수 없는 annotation은 제외
    #   예: Training에 segmentation=[]인 rectangle, 1점짜리 polygon이 있음
    min_points = {"rectangle": 2, "polygon": 3}
    annotations = [
        _parse_annotation(raw, names) for raw in data["annotations"]
        if len(raw["segmentation"]) >= min_points.get(raw["id"].rsplit("_", 1)[0], 1)
    ]

    return Sample(
        image_path=Path(image_path) if image_path else None,
        label_path=Path(label_path),
        width=data["images"]["width"],
        height=data["images"]["height"],
        annotations=annotations,
    )


# ===================================================================
# 데이터셋
# ===================================================================
class BarrierFreeDataset:
    """
    베리어프리존 주행영상 데이터셋 (OOD 평가용)

    폴더 구조:
        <root>/[원천]<name>/<stem>.jpg
        <root>/[라벨]<name>/<stem>.json
    """

    def __init__(self, root):
        self.root = Path(root)
        self.samples: List[Sample] = []
        self.missing_images: List[Path] = []

        for image_path, label_path in tqdm(self.find_pairs(), desc="Loading labels"):
            self.samples.append(load_label(label_path, image_path))

        if not self.samples:
            raise RuntimeError(f"No image-label pairs found under {self.root}")

    def find_pairs(self) -> List[Tuple[Path, Path]]:
        """[라벨] 폴더의 json마다 같은 이름의 [원천] 이미지를 찾는다."""

        pairs = []

        # 폴더 이름의 []가 glob 패턴으로 해석되므로 glob 대신 이름으로 거른다
        label_dirs = [d for d in self.root.iterdir() if d.is_dir() and d.name.startswith(LABEL_DIR_PREFIX)]

        for label_dir in sorted(label_dirs):

            image_dir = label_dir.with_name(IMAGE_DIR_PREFIX + label_dir.name[len(LABEL_DIR_PREFIX):])

            for label_path in sorted(label_dir.glob("*.json")):
                image_path = image_dir / f"{label_path.stem}.jpg"

                if image_path.exists():
                    pairs.append((image_path, label_path))
                else:
                    self.missing_images.append(label_path)

        return pairs

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx) -> Sample:
        return self.samples[idx]

    def category_stats(self) -> Dict[str, dict]:
        """category별 한글 이름 / 종류 / annotation 수 / 등장 이미지 수"""

        stats = {}

        for sample in self.samples:
            for ann in sample.annotations:
                entry = stats.setdefault(ann.category, {"name": ann.name, "kinds": set(),
                                                         "annotations": 0, "images": set()})
                entry["kinds"].add(ann.kind)
                entry["annotations"] += 1
                entry["images"].add(sample.label_path)

        for entry in stats.values():
            entry["images"] = len(entry["images"])

        return dict(sorted(stats.items()))


# ===================================================================
# OOD 평가용 클래스 구성
#   walkway_paved에 보도/차도/이면도로가 모두 섞여 있어서
#   인도보행 영상의 Sidewalk / Roadway / Alley를 하나로 합침
# ===================================================================
OOD_CLASSES = {
    "background": [],
    "sidewalk_roadway_alley": [
        "walkway_paved",                # 포장도로 (아스팔트, 시멘트, 우레탄)
        "walkway_block",                # 보도블럭
        "block_state_normal",           # 보도블럭 정상 (FALLBACKS 참고: walkway_block이 없을 때만 사용)
        "bump_slow",                    # 과속방지턱
    ],
    "braille_block": [
        "brailleblock_dot",             # 점형블록
        "brailleblock_line",            # 선형블록
        "brailleblock_dot_broken",      # 점형블록 파손
        "brailleblock_line_broken",     # 선형블록 파손
    ],
    "crosswalk": [
        "planecrosswalk_normal",        # 평면횡단보도 정상
        "planecrosswalk_broken",        # 평면횡단보도 파손
    ],
    "bike_lane": [
        "bicycleroad_normal",           # 자전거 도로 정상
        "bicycleroad_broken",           # 자전거 도로 파손
    ],
    "caution_zone": [
        "stair_normal",                 # 계단
        "stair_broken",                 # 계단 파손
        "continuity_tree",              # 가로수영역
        "continuity_manhole",           # 맨홀
        "sewer_cross",                  # 격자형 배수구
        "sewer_line",                   # 비 격자형 배수구
    ],
}

OOD_CLASS_NAMES = list(OOD_CLASSES)

# subclass → 대체 대상: 대체 대상 라벨이 이미지에 있으면 이 subclass는 무시
#   block_state_normal은 walkway_block과 거의 같은 영역을 중복으로 칠한 라벨
#   (둘 다 있는 이미지에서 block_state_normal 픽셀의 97% 이상이 walkway_block 안에 있음)
#   → walkway_block이 없는 이미지(주로 동부산)에서만 보도블럭 영역으로 사용
FALLBACKS = {
    "block_state_normal": "walkway_block",
}

OOD_SUBCLASSES = {sub: cls for cls, subs in OOD_CLASSES.items() for sub in subs}


def ood_annotations(sample: Sample) -> List[Annotation]:
    """
    OOD 평가 / 통계에 쓰는 annotation만 골라냄

    - OOD_CLASSES에 속한 polygon만 (rectangle은 bbox라 세그멘테이션이 아님)
    - FALLBACKS 규칙 적용: 대체 대상 라벨이 있는 이미지에서는 해당 subclass를 버림
    """

    categories = sample.categories

    return [
        ann for ann in sample.annotations
        if ann.kind == "polygon"
        and ann.category in OOD_SUBCLASSES
        and FALLBACKS.get(ann.category) not in categories
    ]


# ===================================================================
# OOD 평가: GT 그리기 순서 / 예측 클래스 매핑 / 촬영 세션
# ===================================================================
# 클래스끼리 polygon이 겹치면 뒤에 그린 클래스가 덮어씀
#   넓은 노면(인도/차도/이면도로) → 노면 위 표시(횡단보도, 자전거도로) → 노면 위 객체(점자블록, 주의구역) 순
OOD_DRAW_ORDER = ["sidewalk_roadway_alley", "crosswalk", "bike_lane", "braille_block", "caution_zone"]

# 학습 모델의 8개 클래스(labels.GROUP_NAMES) → OOD 클래스
#   베리어프리존은 보도/차도/이면도로를 구분할 수 없으므로 Sidewalk, Roadway, Alley 예측을 하나로 합침
PRED_TO_OOD = {
    "Background": "background",
    "Sidewalk": "sidewalk_roadway_alley",
    "Braille Block": "braille_block",
    "Roadway": "sidewalk_roadway_alley",
    "Crosswalk": "crosswalk",
    "Alley": "sidewalk_roadway_alley",
    "Bike Lane": "bike_lane",
    "Caution Zone": "caution_zone",
}


def session_key(sample: Sample) -> str:
    """
    촬영 세션 = 지역 폴더 + 수집 장비(collector_id) + 촬영 날짜
    같은 세션의 이미지는 서로 상관이 있으므로 bootstrap에서 한 묶음으로 다룬다.

    예: [라벨]1.동부산실외_베리어프리객체_1/DC0101_2020-10-15 115809_0P.json → "1.동부산실외/DC0101/2020-10-15"
    """

    region = sample.label_path.parent.name[len(LABEL_DIR_PREFIX):].split("_")[0]
    collector, rest = sample.image_path.stem.split("_", 1)

    return f"{region}/{collector}/{rest.split(' ')[0]}"
