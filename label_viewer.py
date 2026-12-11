import argparse

from seg.barrierfree import BarrierFreeDataset
from seg.label_viewer import LabelViewer


def parse_args():
    parser = argparse.ArgumentParser(description="베리어프리존 [원천] 이미지 위에 [라벨] 세그멘테이션을 마스킹해서 검토하는 UI")

    parser.add_argument("--root",
                        default="/media/taein/PortableSSD/TaeinKim/베리어프리존(장애물 없는 생활공간) 주행영상/Validation",
                        help="[원천]*, [라벨]* 폴더가 있는 데이터셋 폴더")
    parser.add_argument("--review", default="manifests/barrierfree_review.json",
                        help="OK / NG 검토 결과를 저장할 JSON (있으면 이어서 검토)")

    return parser.parse_args()


def main():
    args = parse_args()

    dataset = BarrierFreeDataset(args.root)
    print(f"Loaded {len(dataset)} samples from {args.root}")

    if dataset.missing_images:
        print(f"[WARN] {len(dataset.missing_images)} labels have no matching image")

    viewer = LabelViewer(dataset, review_path=args.review)
    viewer.run()


if __name__ == "__main__":
    main()


"""
실행 명령어 예시:
    python label_viewer.py                                            # 베리어프리존 Validation 검토
    python label_viewer.py --review manifests/barrierfree_review_v2.json

단축키:
    ← / →, A / D : 이전 / 다음 이미지
    Space        : 마스크 켜기 / 끄기
    1 / O        : OK,  2 / X : NG  (표시 후 다음 이미지로 이동)
    0            : 검토 표시 지우기
    이미지 클릭  : 클릭 위치의 annotation 강조,  Esc : 강조 해제
"""
