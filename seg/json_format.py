import json
import os
from pathlib import Path
from typing import List, Optional


# ===================================================================
# JSON 문자열 포맷팅
# ===================================================================
def _is_scalar(value) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))


def format_json(obj, indent: int = 2, level: int = 0) -> str:
    """
    json.dumps(indent=...)와 같지만, 스칼라만 담긴 리스트는 한 줄로 유지

    예: segmentation 좌표 [x, y]가 4줄로 펼쳐지지 않고 한 줄로 출력됨
    """

    pad = " " * (indent * level)
    pad_in = " " * (indent * (level + 1))

    if isinstance(obj, dict):
        if not obj:
            return "{}"

        items = [
            f"{pad_in}{json.dumps(key, ensure_ascii=False)}: {format_json(value, indent, level + 1)}"
            for key, value in obj.items()
        ]

        return "{\n" + ",\n".join(items) + "\n" + pad + "}"

    if isinstance(obj, list):
        if not obj:
            return "[]"

        if all(_is_scalar(value) for value in obj):
            return json.dumps(obj, ensure_ascii=False)

        items = [pad_in + format_json(value, indent, level + 1) for value in obj]

        return "[\n" + ",\n".join(items) + "\n" + pad + "]"

    return json.dumps(obj, ensure_ascii=False)


# ===================================================================
# 폴더 단위 변환
# ===================================================================
class JsonPrettifier:
    """
    한 줄로 저장된 JSON 파일들을 보기 좋게 들여쓰기해서 다시 저장

    - 한글은 그대로 저장 (ensure_ascii=False)
    - 저장 전 원본과 내용이 동일한지 검증
    - 임시 파일에 쓴 뒤 교체하므로 중간에 끊겨도 원본이 깨지지 않음
    - out_root를 비우면 제자리 덮어쓰기, 지정하면 폴더 구조를 유지해서 따로 저장
    """

    def __init__(self, indent: int = 2):
        self.indent = indent

    @staticmethod
    def find_files(root) -> List[Path]:
        root = Path(root)

        return [root] if root.is_file() else sorted(root.rglob("*.json"))

    def convert(self, src: Path, dst: Path) -> bool:
        """변환했으면 True, 이미 같은 형태라 건너뛰었으면 False"""

        raw = src.read_text(encoding="utf-8-sig")
        data = json.loads(raw)

        out = format_json(data, self.indent) + "\n"

        if json.loads(out) != data:
            raise ValueError("formatted output differs from original")

        if dst == src and raw == out:
            return False

        dst.parent.mkdir(parents=True, exist_ok=True)

        tmp = dst.with_name(dst.name + ".tmp")
        tmp.write_text(out, encoding="utf-8")
        os.replace(tmp, dst)

        return True

    def run(self, root, out_root: Optional[str] = None, log_every: int = 500) -> dict:
        root = Path(root).resolve()
        base = root.parent if root.is_file() else root
        out_root = Path(out_root).resolve() if out_root else None

        files = self.find_files(root)
        counts = {"converted": 0, "skipped": 0, "failed": 0}

        for i, src in enumerate(files, 1):
            dst = out_root / src.relative_to(base) if out_root else src

            try:
                key = "converted" if self.convert(src, dst) else "skipped"
            except Exception as e:
                key = "failed"
                print(f"[FAIL] {src}: {e}")

            counts[key] += 1

            if i % log_every == 0 or i == len(files):
                print(f"{i}/{len(files)} | converted {counts['converted']}, "
                      f"skipped {counts['skipped']}, failed {counts['failed']}")

        return counts
