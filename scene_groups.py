import argparse
import json
from pathlib import Path

from seg.scene_groups import SceneGroupBuilder, load_scene_groups, save_scene_groups, summarize_scene_groups


def parse_args():
    parser = argparse.ArgumentParser(description="인도보행 영상: DINOv2 유사도로 거의 같은 장면을 묶어 장면 그룹 생성 (비디오 ID 대용)")

    parser.add_argument("--manifest", default="manifests/split_frame_seed42.json")
    parser.add_argument("--data-root", default=None,
                        help="데이터 폴더 (기본: manifest의 data_root)")
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.92, 0.94],
                        help="장면 그룹 유사도 기준 (0.94: 같은 장소 수준, 0.92: 민감도 확인용)")
    parser.add_argument("--out", default="trained_models/pt/scene_groups/split_frame_seed42.npz")
    parser.add_argument("--reuse-embeddings", action="store_true",
                        help="--out에 저장된 임베딩을 다시 쓰고 유사도 / 그룹만 다시 계산")
    parser.add_argument("--device", default="cuda")

    return parser.parse_args()


def main():
    args = parse_args()
    out = Path(args.out)

    emb = load_scene_groups(out)["emb"] if args.reuse_embeddings else None
    result = SceneGroupBuilder(args.manifest, args.data_root, args.thresholds, args.device).run(emb)
    save_scene_groups(out, result)

    summary = summarize_scene_groups(result)
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved to {out} (+ .json)")


if __name__ == "__main__":
    main()


"""
실행 명령어 예시:
    python scene_groups.py --data-root "/media/taein/PortableSSD/TaeinKim/인도보행 영상/서피스마스킹"

    # 임베딩은 그대로 두고 threshold만 바꿔서 다시 묶기
    python scene_groups.py --reuse-embeddings --thresholds 0.90 0.92 0.94 0.96
"""
