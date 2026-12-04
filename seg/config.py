import argparse
import json
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from pathlib import Path


@dataclass
class DataConfig:
    manifest: str = "manifests/split_frame_seed42.json"  # make_manifest.py로 생성한 분할 파일
    data_root: str = ""  # 비우면 manifest에 기록된 경로 사용 (데이터 위치가 바뀌었을 때만 지정)
    img_size: int = 512

    batch_size: int = 4
    num_workers: int = 8

    hflip: bool = True
    color_jitter: bool = True


@dataclass
class ModelConfig:
    backbone_name: str = "efficientnet_b0"
    backbone_pretrained: bool = True

    W_bifpn: int = 96
    D_bifpn: int = 2

    W_class: int = 32
    D_class: int = 2


@dataclass
class TrainConfig:
    epochs: int = 50
    lr: float = 1e-4
    scheduler: str = "none"  # none: 고정 lr / onecycle: warmup + cosine 감소
    weight_decay: float = 1e-4
    patience: int = 3
    amp: bool = True
    seed: int = 42

    out_dir: str = "trained_models/pt"
    run_name: str = ""
    resume: str = ""


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @property
    def run_dir(self) -> Path:
        return Path(self.train.out_dir) / self.train.run_name

    # ---------------------------------------------------------------
    # 저장 / 불러오기
    # ---------------------------------------------------------------
    def save(self, path):
        text = json.dumps(asdict(self), indent=2, ensure_ascii=False)
        Path(path).write_text(text)

    @classmethod
    def load(cls, path) -> "Config":
        d = json.loads(Path(path).read_text())

        return cls(
            data=DataConfig(**d["data"]),
            model=ModelConfig(**d["model"]),
            train=TrainConfig(**d["train"]),
        )

    # ---------------------------------------------------------------
    # 커맨드라인 인자 → Config
    # ---------------------------------------------------------------
    @classmethod
    def from_args(cls, argv=None) -> "Config":
        cfg = cls()
        sections = [cfg.data, cfg.model, cfg.train]

        # 1. 모든 설정 필드를 --옵션으로 등록 (예: batch_size → --batch-size)
        parser = argparse.ArgumentParser(description="EfficientDet-Seg training")

        for section in sections:
            for f in fields(section):
                flag = "--" + f.name.replace("_", "-")
                default = getattr(section, f.name)

                if isinstance(default, bool):
                    parser.add_argument(
                        flag, dest=f.name, default=default,
                        action=argparse.BooleanOptionalAction,
                    )
                else:
                    parser.add_argument(
                        flag, dest=f.name, default=default, type=type(default),
                    )

        # 2. 입력받은 값을 Config에 반영
        args = vars(parser.parse_args(argv))

        for section in sections:
            for f in fields(section):
                setattr(section, f.name, args[f.name])

        # 3. run 폴더 이름 결정
        if not cfg.train.run_name and cfg.train.resume:
            # resume 시 last.pt가 있는 폴더를 그대로 사용
            resume_dir = Path(cfg.train.resume).parent
            cfg.train.out_dir = str(resume_dir.parent)
            cfg.train.run_name = resume_dir.name

        elif not cfg.train.run_name:
            cfg.train.run_name = datetime.now().strftime("effdet_seg_%y%m%d_%H%M")

        return cfg
