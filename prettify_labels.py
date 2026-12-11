import argparse

from seg.json_format import JsonPrettifier


def parse_args():
    parser = argparse.ArgumentParser(description="한 줄로 된 라벨 JSON 파일을 보기 좋게 들여쓰기")

    parser.add_argument("--root",
                        default="/media/taein/PortableSSD/TaeinKim/베리어프리존(장애물 없는 생활공간) 주행영상/Validation",
                        help="JSON 파일을 재귀적으로 찾을 폴더 (또는 단일 .json 파일)")
    parser.add_argument("--out", default="",
                        help="출력 폴더 (비우면 제자리 덮어쓰기)")
    parser.add_argument("--indent", type=int, default=2)

    return parser.parse_args()


def main():
    args = parse_args()

    prettifier = JsonPrettifier(indent=args.indent)
    counts = prettifier.run(args.root, out_root=args.out or None)

    print(f"\nDone: {counts}")


if __name__ == "__main__":
    main()


"""
실행 명령어 예시:
    python prettify_labels.py                                        # 베리어프리존 Validation 제자리 변환
    python prettify_labels.py --out /path/to/Validation_pretty       # 원본 유지, 별도 폴더에 저장
    python prettify_labels.py --root /path/to/labels --indent 4
"""
