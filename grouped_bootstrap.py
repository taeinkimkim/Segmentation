import argparse
import json
from pathlib import Path

import numpy as np

from seg.grouped_bootstrap import GroupedBootstrap, load_id_counts, load_ood_counts, scene_disjoint_subsets, to_six
from seg.scene_groups import load_scene_groups


# run 폴더 이름 패턴 (표의 행 순서 그대로: 외부 모델 → EffDet 기본 구성 → 최종)
MODELS = {
    "Fast-SCNN": "fast_scnn_seed_{seed}",
    "BiSeNetV1": "bisenetv1_seed_{seed}",
    "PIDNet-S": "pidnet_s_seed_{seed}",
    "Baseline (64/3/64/3)": "effdet_seg_64_3_64_3_seed_{seed}",
    "Final (96/3/32/1)": "effdet_seg_96_3_32_1_seed_{seed}",
}
REFERENCE = "Final (96/3/32/1)"


def parse_args():
    parser = argparse.ArgumentParser(description="ID 장면 그룹 / OOD 촬영 세션 단위 paired bootstrap (seed 평균 mIoU의 95% 신뢰구간)")

    parser.add_argument("--runs-dir", default="trained_models/pt/patience3")
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 42, 73])
    parser.add_argument("--scene-groups", default="trained_models/pt/scene_groups/split_frame_seed42.npz",
                        help="scene_groups.py 결과")
    parser.add_argument("--threshold", default="0.94", help="ID 장면 그룹 기준 (scene_groups.py --thresholds 중 하나)")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--out", default="trained_models/pt/grouped_bootstrap.json")

    return parser.parse_args()


def main():
    args = parse_args()
    runs_dir = Path(args.runs_dir)

    def dirs(pattern):
        return [runs_dir / pattern.format(seed=s) for s in args.seeds]

    # 1. ID test: 장면 그룹 단위 (8 / 6 클래스)
    scenes = load_scene_groups(args.scene_groups)
    test = scenes["split"] == "test"
    test_paths = scenes["paths"][test]

    id8 = {}

    for name, pattern in MODELS.items():
        id8[name] = []

        for run_dir in dirs(pattern):
            images, cm = load_id_counts(run_dir)
            assert len(images) == len(test_paths) and all(a.endswith(b) for a, b in zip(images, test_paths)), \
                f"{run_dir}: test 이미지 순서가 scene_groups와 다름"
            id8[name].append(cm)

    id6 = {name: [to_six(cm) for cm in runs] for name, runs in id8.items()}

    boot = GroupedBootstrap(scenes[f"groups_{args.threshold}"][test], n_boot=args.n_boot)
    nn_sim = scenes["nn_sim"][test]            # test → 가장 비슷한 train
    nn_sim_val = scenes["nn_sim_val"][test]    # test → 가장 비슷한 val (early stopping / 구성 선택에 쓰인 데이터)

    # 2. OOD: 촬영 세션 단위 (외부 모델 + 최종, Table 3과 같은 모델)
    ood_models = {name: p for name, p in MODELS.items() if not name.startswith("Baseline")}
    ood, sessions = {}, None

    for name, pattern in ood_models.items():
        ood[name] = []

        for run_dir in dirs(pattern):
            s, cm = load_ood_counts(run_dir)
            assert sessions is None or s == sessions, f"{run_dir}: OOD 이미지 순서가 다른 run과 다름"
            sessions = s
            ood[name].append(cm)

    result = {
        "seeds": args.seeds,
        "id": {
            "threshold": float(args.threshold),
            "num_images": int(test.sum()),
            "miou_8": boot.run(id8, REFERENCE),
            "miou_6": boot.run(id6, REFERENCE),
            "scene_disjoint_8": scene_disjoint_subsets(id8, nn_sim),
            "scene_disjoint_6": scene_disjoint_subsets(id6, nn_sim),
            "scene_disjoint_val_8": scene_disjoint_subsets(id8, nn_sim_val),
            "scene_disjoint_val_6": scene_disjoint_subsets(id6, nn_sim_val),
        },
        "ood": {
            "num_images": len(sessions),
            "miou_6": GroupedBootstrap(sessions, n_boot=args.n_boot).run(ood, REFERENCE),
        },
    }

    out = Path(args.out)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    for key in ("miou_8", "miou_6"):
        print(f"[ID {key}] groups={result['id'][key]['n_groups']}")
        _print(result["id"][key])

    print(f"[OOD miou_6] sessions={result['ood']['miou_6']['n_groups']}")
    _print(result["ood"]["miou_6"])
    print(f"Saved to {out}")


def _print(res):
    for name, r in res["models"].items():
        d = r.get("diff_vs_reference")
        diff = f" | Δ {d['mean']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] P>0={d['p_positive']:.3f}" if d else ""
        print(f"  {name:22s} {r['miou_mean']:.4f} ± {r['miou_std']:.4f} [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]{diff}")


if __name__ == "__main__":
    main()


"""
실행 명령어 예시:
    # 1. 장면 그룹 (DINOv2 임베딩, 약 10분)
    python scene_groups.py --data-root "/media/taein/PortableSSD/TaeinKim/인도보행 영상/서피스마스킹"

    # 2. 모든 run의 test 이미지별 카운트 (다른 PC에서 학습한 run은 --data-root로 경로 지정)
    python evaluate_raw.py --per-image --data-root "/media/taein/PortableSSD/TaeinKim/인도보행 영상/서피스마스킹" \
        --run-dirs trained_models/pt/patience3/{fast_scnn,bisenetv1,pidnet_s}_seed_{17,42,73} \
                   trained_models/pt/patience3/effdet_seg_{96_3_32_1,64_3_64_3}_seed_{17,42,73}

    # 3. bootstrap (OOD는 evaluate_ood.py 결과의 counts.npz / per_image.csv 사용)
    python grouped_bootstrap.py

    # 4. docx 표 (paper_docx 폴더에서 npm install 한 번)
    node paper_docx/grouped_bootstrap_tables.js trained_models/pt/grouped_bootstrap.json \
        trained_models/pt/scene_groups/split_frame_seed42.json trained_models/pt/grouped_bootstrap_tables.docx
"""
