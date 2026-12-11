import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .utils import tqdm


# ===================================================================
# 장면 그룹 (scene group)
#   인도보행 영상 데이터셋에는 원본 비디오 / 촬영 장소 / 세션 ID가 없음
#   (Surface_XXX 폴더는 CVAT 어노테이션 작업 단위라서, 한 폴더 안의 연속 번호 프레임도 서로 다른 장소)
#   → 이미지 임베딩(DINOv2) 유사도로 "거의 같은 장면"을 찾아서 묶고, 이 묶음을 비디오 대신 grouped 분석 단위로 사용
#
#   threshold 0.94: 눈으로 확인했을 때 같은 장소 / 같은 시점에 가까운 쌍 (0.90 근처는 비슷한 종류의 노면일 뿐인 쌍이 섞임)
# ===================================================================
EMBED_MODEL = "facebook/dinov2-base"
EMBED_SIZE = (392, 224)     # (W, H) 원본 16:9에 가깝게, patch 14의 배수
SPLITS = ("train", "val", "test")

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class _ImageDataset(Dataset):
    def __init__(self, paths: List[Path]):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        image = Image.open(self.paths[idx])
        image.draft("RGB", (EMBED_SIZE[0] + 88, EMBED_SIZE[1] + 46))   # JPEG 축소 디코딩 (속도)
        image = image.convert("RGB").resize(EMBED_SIZE, Image.BILINEAR)

        x = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255
        return (x - IMAGENET_MEAN) / IMAGENET_STD


class SceneEmbedder:
    """DINOv2 이미지 임베딩: [CLS 토큰, patch 토큰 평균]을 이어 붙인 뒤 L2 정규화 → 코사인 유사도 = 내적"""

    def __init__(self, device="cuda", batch_size=64, workers=8):
        from transformers import AutoModel

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.half = self.device.type == "cuda"
        self.batch_size = batch_size
        self.workers = workers

        self.model = AutoModel.from_pretrained(EMBED_MODEL).to(self.device).eval()

        if self.half:
            self.model = self.model.half()

    @torch.no_grad()
    def __call__(self, paths: List[Path]) -> np.ndarray:
        loader = DataLoader(_ImageDataset(paths), batch_size=self.batch_size, num_workers=self.workers)
        out = []

        for x in tqdm(loader, desc="embed", leave=False):
            x = x.to(self.device)
            h = self.model(pixel_values=x.half() if self.half else x).last_hidden_state
            feat = torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1).float()
            out.append(torch.nn.functional.normalize(feat, dim=1).cpu())

        return torch.cat(out).numpy()


def nearest_similarity(emb: np.ndarray, query: np.ndarray, ref: np.ndarray, device="cuda", chunk=4096):
    """query 이미지마다 ref 이미지 중 가장 비슷한 것의 (코사인 유사도, ref 인덱스)"""

    device = torch.device(device if torch.cuda.is_available() else "cpu")
    E = torch.from_numpy(emb.astype(np.float32)).to(device)
    R = E[torch.from_numpy(ref).to(device)]
    sims, idxs = [], []

    for s in range(0, len(query), chunk):
        S = E[torch.from_numpy(query[s:s + chunk]).to(device)] @ R.T
        v, i = S.max(1)
        sims.append(v.cpu().numpy())
        idxs.append(ref[i.cpu().numpy()])

    return np.concatenate(sims), np.concatenate(idxs)


def scene_clusters(emb: np.ndarray, threshold: float, device="cuda", chunk=4096) -> np.ndarray:
    """
    유사도 threshold 이상인 이미지끼리 간선으로 잇고 connected component = 장면 그룹 → 이미지별 그룹 번호

    전체 분할(train / val / test)을 한꺼번에 묶어서, test 그룹이 train과 겹치는지도 같은 번호로 확인 가능
    """

    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    device = torch.device(device if torch.cuda.is_available() else "cpu")
    E = torch.from_numpy(emb.astype(np.float32)).to(device)
    n = len(E)
    rows, cols = [], []

    for s in range(0, n, chunk):
        i, j = torch.nonzero(E[s:s + chunk] @ E.T >= threshold, as_tuple=True)
        rows.append((i + s).cpu().numpy())
        cols.append(j.cpu().numpy())

    rows, cols = np.concatenate(rows), np.concatenate(cols)
    graph = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n, n))

    return connected_components(graph, directed=False)[1]


class SceneGroupBuilder:
    """
    manifest의 모든 이미지 → 임베딩 → (1) test / val 이미지별 가장 비슷한 train 이미지 유사도 (2) threshold별 장면 그룹

    결과(npz):
      paths, split            : manifest 순서 그대로 (train → val → test)
      emb                     : (N, 1536) float16
      nn_sim, nn_idx          : 이미지별 가장 비슷한 train 이미지 (train 이미지 자신은 계산하지 않음 = NaN / -1)
      nn_sim_val, nn_idx_val  : 이미지별 가장 비슷한 val 이미지 (val 이미지 자신은 계산하지 않음 = NaN / -1)
                                val은 early stopping / 구성 선택에 쓰였으므로 test와 val의 장면 중복도 따로 확인
      groups_<thr>            : threshold별 장면 그룹 번호
    """

    def __init__(self, manifest_path, data_root, thresholds=(0.92, 0.94), device="cuda"):
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))

        self.data_root = Path(data_root or manifest["meta"]["data_root"])
        self.items = [(name, pair[0]) for name in SPLITS for pair in manifest["splits"][name]]
        self.thresholds = thresholds
        self.device = device

    def run(self, emb: np.ndarray = None) -> Dict[str, np.ndarray]:
        split = np.array([s for s, _ in self.items])
        paths = np.array([p for _, p in self.items])

        if emb is None:
            emb = SceneEmbedder(self.device)([self.data_root / p for p in paths])

        # 저장하는 float16 값으로 유사도 / 그룹을 계산 → 새로 임베딩했을 때와 --reuse-embeddings 결과가 같음
        emb = emb.astype(np.float16)
        out = {"paths": paths, "split": split, "emb": emb}

        for ref_split, suffix in (("train", ""), ("val", "_val")):
            ref = np.where(split == ref_split)[0]
            query = np.where(split != ref_split)[0]

            nn_sim = np.full(len(split), np.nan, dtype=np.float32)
            nn_idx = np.full(len(split), -1, dtype=np.int64)
            nn_sim[query], nn_idx[query] = nearest_similarity(emb, query, ref, self.device)

            out[f"nn_sim{suffix}"], out[f"nn_idx{suffix}"] = nn_sim, nn_idx

        for thr in self.thresholds:
            out[f"groups_{thr:.2f}"] = scene_clusters(emb, thr, self.device)

        return out


def save_scene_groups(path, result: Dict[str, np.ndarray]):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **result)


def load_scene_groups(path) -> Dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def summarize_scene_groups(result: Dict[str, np.ndarray], split="test") -> dict:
    """논문 본문용 요약: split 이미지 중 train에 거의 같은 장면이 있는 비율, 장면 그룹 수"""

    mask = result["split"] == split
    sim = result["nn_sim"][mask]
    sim_val = result["nn_sim_val"][mask]
    train_groups = {thr: set(result[k][result["split"] == "train"])
                    for k in result if k.startswith("groups_") for thr in [k[len("groups_"):]]}

    summary = {
        "split": split,
        "num_images_all": int(len(mask)),
        "num_images": int(mask.sum()),
        "nn_sim_quantiles": dict(zip(["p05", "p25", "p50", "p75", "p95"],
                                     np.quantile(sim, [0.05, 0.25, 0.5, 0.75, 0.95]).round(4).tolist())),
        "near_duplicate": {},
    }

    for thr, groups_train in train_groups.items():
        groups = result[f"groups_{thr}"][mask]
        summary["near_duplicate"][thr] = {
            "images_with_train_match": int((sim >= float(thr)).sum()),
            "images_with_val_match": int((sim_val >= float(thr)).sum()),
            "ratio": round(float((sim >= float(thr)).mean()), 4),
            "num_groups": int(len(np.unique(groups))),
            "images_in_groups_shared_with_train": int(np.isin(groups, list(groups_train)).sum()),
        }

    return summary
