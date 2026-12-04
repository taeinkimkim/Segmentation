import json
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple


Pair = Tuple[str, str]  # (image_path, mask_path)

SPLITS = ("train", "val", "test")


# ===================================================================
# 이미지-마스크 쌍 찾기
# ===================================================================
def find_pairs(root) -> List[Pair]:
    """root 아래 모든 `<seq>/MASK/` 폴더를 찾아 `<seq>/x.jpg` ↔ `<seq>/MASK/x.png` 쌍을 만든다."""
    
    pairs = []

    for mask_dir in sorted(Path(root).rglob("MASK")):
        if not mask_dir.is_dir():
            continue

        for img in sorted(mask_dir.parent.glob("*.jpg")):
            mask = mask_dir / f"{img.stem}.png"

            if mask.exists():
                pairs.append((str(img), str(mask)))

    if not pairs:
        raise RuntimeError(f"No image-mask pairs found under {root}")

    return pairs


# ===================================================================
# train / val / test 분할
# ===================================================================
class DatasetSplitter:
    """
    by="folder": 같은 시퀀스 폴더의 연속 프레임이 train/val에 섞이지 않도록 폴더 단위로 분할
    by="frame" : 프레임 단위 랜덤 분할
    """

    def __init__(self, val_ratio=0.1, test_ratio=0.1, by="frame", seed=42):
        assert by in ("folder", "frame")

        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.by = by
        self.seed = seed

    def split(self, pairs: List[Pair]) -> Dict[str, List[Pair]]:
        # 1. 분할 단위(폴더 or 프레임)로 묶기
        groups = defaultdict(list)

        for pair in pairs:
            img_path = pair[0]
            key = str(Path(img_path).parent) if self.by == "folder" else img_path
            groups[key].append(pair)

        # 2. 고정 시드로 섞기
        keys = sorted(groups)
        random.Random(self.seed).shuffle(keys)

        # 3. 비율대로 자르기
        n_val = int(len(keys) * self.val_ratio)
        n_test = int(len(keys) * self.test_ratio)

        split_keys = {
            "train": keys[n_val + n_test:],
            "val": keys[:n_val],
            "test": keys[n_val:n_val + n_test],
        }

        return {
            name: [pair for key in ks for pair in groups[key]]
            for name, ks in split_keys.items()
        }


# ===================================================================
# Manifest: 분할 결과를 파일로 고정
# ===================================================================
class Manifest:
    """
    데이터 분할 결과 파일 (JSON)

    {
      "meta":  {"data_root", "split_by", "seed", "val_ratio", "test_ratio", "counts", "created"},
      "splits": {"train": [[img, mask], ...], "val": [...], "test": [...]}
    }

    경로는 data_root 기준 상대경로로 저장하므로, 데이터 폴더 위치가 바뀌어도
    data_root만 바꿔서 그대로 사용할 수 있다.
    """

    def __init__(self, meta: dict, splits: Dict[str, List[Pair]]):
        self.meta = meta
        self.splits = splits  # 상대경로

    # ---------------------------------------------------------------
    # 생성 / 저장 / 불러오기
    # ---------------------------------------------------------------
    @classmethod
    def build(cls, data_root, val_ratio=0.1, test_ratio=0.1, by="frame", seed=42) -> "Manifest":
        root = Path(data_root)

        pairs = find_pairs(root)
        splitter = DatasetSplitter(val_ratio, test_ratio, by, seed)
        abs_splits = splitter.split(pairs)

        rel_splits = {
            name: [cls._relative(pair, root) for pair in split_pairs]
            for name, split_pairs in abs_splits.items()
        }

        meta = {
            "data_root": str(root),
            "split_by": by,
            "seed": seed,
            "val_ratio": val_ratio,
            "test_ratio": test_ratio,
            "counts": {name: len(p) for name, p in rel_splits.items()},
            "created": datetime.now().isoformat(timespec="seconds"),
        }

        return cls(meta, rel_splits)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {"meta": self.meta, "splits": self.splits}
        path.write_text(json.dumps(data, indent=1, ensure_ascii=False))

    @classmethod
    def load(cls, path) -> "Manifest":
        data = json.loads(Path(path).read_text())

        splits = {
            name: [tuple(pair) for pair in pairs]
            for name, pairs in data["splits"].items()
        }

        return cls(data["meta"], splits)

    # ---------------------------------------------------------------
    # 사용
    # ---------------------------------------------------------------
    def pairs(self, split: str, data_root: str = "") -> List[Pair]:
        """split의 (image, mask) 절대경로 목록. data_root를 주면 manifest의 경로 대신 사용."""

        root = Path(data_root or self.meta["data_root"])

        return [(str(root / img), str(root / mask)) for img, mask in self.splits[split]]

    def summary(self) -> str:
        m = self.meta
        counts = " / ".join(f"{name}: {n}" for name, n in m["counts"].items())

        return f"split_by={m['split_by']}, seed={m['seed']} | {counts}"

    @staticmethod
    def _relative(pair: Pair, root: Path) -> Pair:
        img, mask = pair
        return (str(Path(img).relative_to(root)), str(Path(mask).relative_to(root)))
