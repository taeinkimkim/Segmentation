import json
import os
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from .barrierfree import BarrierFreeDataset


# ===================================================================
# 삭제 규칙
# ===================================================================
@dataclass(frozen=True)
class RemoveRule:
    """
    이미지의 category 집합이 아래 조건을 모두 만족하면 삭제 대상

    has_any : 이 중 하나 이상 있음 (비우면 조건 없음)
    has_all : 모두 있음
    lacks   : 이 중 어느 것도 없음
    """

    name: str
    description: str
    has_any: tuple = ()
    has_all: tuple = ()
    lacks: tuple = ()

    def matches(self, categories: set) -> bool:
        if self.has_any and not categories & set(self.has_any):
            return False

        if not set(self.has_all) <= categories:
            return False

        return not categories & set(self.lacks)


RULES = [
    RemoveRule(
        name="block_attr_without_walkway_block",
        description="보도블럭 속성 라벨은 있는데 '보도블럭' 라벨이 없음 ('보도블럭 정상'은 제외)",
        has_any=(
            "block_kind_good", "block_kind_bad",                                    # 주행성 좋음 / 나쁨
            "flatness_A", "flatness_B", "flatness_C", "flatness_D", "flatness_E",   # A(Very Good) ~ E(Very Poor)
            "block_state_broken",                                                   # 보도블럭 파손
        ),                                                                          # 보도블럭 정상(block_state_normal)은 규칙에서 제외
        lacks=("walkway_block",),                                                   # 보도블럭
    ),
    RemoveRule(
        name="paved_attr_without_walkway_paved",
        description="포장도로 속성 라벨은 있는데 '포장도로' 라벨이 없음",
        has_any=("paved_state_normal", "paved_state_broken"),                       # 포장도로 정상 / 파손
        lacks=("walkway_paved",),                                                   # 포장도로
    ),
    RemoveRule(
        name="indoor_parking",
        description="'주차공간'과 '기둥'이 모두 있음 (실내 주차장일 가능성 높음)",
        has_all=("parkspace", "pillar"),                                            # 주차공간, 기둥
    ),
]


# ===================================================================
# 삭제 대상 찾기 / 적용
# ===================================================================
class DatasetCleaner:
    """
    RULES에 걸리는 이미지-라벨 쌍을 찾아서 이동(기본) 또는 영구 삭제

    이동할 때는 trash_dir 아래에 dataset root 기준 폴더 구조를 그대로 유지하므로
    파일을 다시 옮기기만 하면 복구할 수 있다.
    """

    def __init__(self, dataset: BarrierFreeDataset, rules: List[RemoveRule] = RULES):
        self.dataset = dataset
        self.rules = rules
        self.targets = self.find()

    def find(self) -> Dict[int, List[str]]:
        """삭제 대상 sample index → 걸린 규칙 이름 목록"""

        targets = {}

        for i, sample in enumerate(self.dataset.samples):
            matched = [rule.name for rule in self.rules if rule.matches(sample.categories)]

            if matched:
                targets[i] = matched

        return targets

    def summary(self) -> str:
        total = len(self.dataset)
        lines = []

        for rule in self.rules:
            count = sum(rule.name in matched for matched in self.targets.values())
            lines.append(f"  {rule.name:<36} {count:>6}  {rule.description}")

        overlap = sum(len(matched) > 1 for matched in self.targets.values())

        lines.append(f"  {'(2개 이상 규칙에 중복)':<34} {overlap:>6}")
        lines.append(f"\n삭제 대상 {len(self.targets)} / 전체 {total}  →  남는 데이터 {total - len(self.targets)}")

        return "\n".join(lines)

    def save_report(self, path, applied: str):
        root = self.dataset.root

        data = {
            "root": str(root),
            "created": datetime.now().isoformat(timespec="seconds"),
            "applied": applied,
            "rules": {rule.name: rule.description for rule in self.rules},
            "num_total": len(self.dataset),
            "num_removed": len(self.targets),
            "removed": {
                self.dataset[i].label_path.relative_to(root).as_posix(): matched
                for i, matched in sorted(self.targets.items())
            },
        }

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def restore(self, dest_root):
        """
        dataset이 제거 폴더(trash)일 때 사용: 현재 규칙에 더 이상 걸리지 않는 쌍을 원래 폴더로 되돌림
        (규칙을 완화한 뒤 이전에 옮겨둔 데이터를 복구하는 용도)
        """

        root = self.dataset.root
        restored = [i for i in range(len(self.dataset)) if i not in self.targets]

        for i in restored:
            sample = self.dataset[i]

            for src in (sample.image_path, sample.label_path):
                dst = Path(dest_root) / src.relative_to(root)

                if dst.exists():
                    raise FileExistsError(f"{dst} already exists")

                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(src, dst)

        return len(restored)

    def apply(self, trash_dir=None, delete=False):
        """delete=False면 trash_dir로 이동, True면 영구 삭제"""

        root = self.dataset.root

        for i in sorted(self.targets):
            sample = self.dataset[i]

            for src in (sample.image_path, sample.label_path):
                if delete:
                    os.remove(src)
                    continue

                dst = Path(trash_dir) / src.relative_to(root)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(src, dst)
