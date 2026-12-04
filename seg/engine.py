import csv
from pathlib import Path
import torch
import torch.nn as nn

from .labels import N_CLASSES
from .metrics import SegMetrics, save_metrics_json
from .utils import tqdm
from .visualize import plot_confusion_matrix


# ===================================================================
# 평가
# ===================================================================
class Evaluator:
    """loader 전체에 대해 평균 loss와 mIoU / pixel acc 계산"""

    def __init__(self, device, n_classes=N_CLASSES, amp=True):
        self.device = device
        self.amp = amp and device.type == "cuda"

        self.criterion = nn.CrossEntropyLoss()
        self.metrics = SegMetrics(n_classes, device)

    @torch.no_grad()
    def run(self, model, loader, desc="Val", on_batch=None) -> dict:
        model.eval()
        self.metrics.reset()
        total_loss = 0.0

        pbar = tqdm(loader, desc=desc, leave=False)

        for imgs, masks in pbar:
            imgs = imgs.to(self.device, non_blocking=True)
            masks = masks.to(self.device, non_blocking=True)

            # forward
            with torch.autocast(self.device.type, enabled=self.amp):
                logits = model(imgs)

            loss = self.criterion(logits.float(), masks)

            # 누적
            total_loss += loss.item()
            self.metrics.update(logits, masks)
            pbar.set_postfix(loss=f"{loss.item():.4f}")

            # 시각화 등 추가 작업 (evaluate.py --save-vis)
            if on_batch is not None:
                on_batch(imgs, masks, logits)

        result = self.metrics.compute()
        result["loss"] = total_loss / max(len(loader), 1)

        return result


# ===================================================================
# 체크포인트 / 기록
# ===================================================================
class CheckpointManager:
    """
    best.pt : state_dict만 저장 (ONNX 변환과 호환)
    last.pt : resume용 전체 상태 저장
    """

    def __init__(self, run_dir: Path):
        self.best_path = run_dir / "best.pt"
        self.last_path = run_dir / "last.pt"

    def save_best(self, model):
        torch.save(model.state_dict(), self.best_path)

    def save_last(self, model, optimizer, scheduler, scaler, epoch, best_score):
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "best_score": best_score,
        }
        torch.save(state, self.last_path)


class HistoryLogger:
    """epoch별 지표를 history.csv에 한 줄씩 추가"""

    def __init__(self, path: Path):
        self.path = path

    def log(self, row: dict):
        is_new_file = not self.path.exists()

        with open(self.path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))

            if is_new_file:
                writer.writeheader()

            writer.writerow(row)


# ===================================================================
# 학습
# ===================================================================
class Trainer:
    def __init__(self, cfg, model, train_loader, val_loader, device, logger):
        self.cfg = cfg
        self.tcfg = cfg.train
        self.device = device
        self.logger = logger
        self.amp = self.tcfg.amp and device.type == "cuda"

        # 모델 / 데이터
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader

        # loss / optimizer / scheduler / AMP scaler
        self.criterion = nn.CrossEntropyLoss()

        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.tcfg.lr,
            weight_decay=self.tcfg.weight_decay,
        )

        self.scheduler = self.build_scheduler()

        self.scaler = torch.amp.GradScaler(device.type, enabled=self.amp)

        # 평가 / 저장
        self.evaluator = Evaluator(device, amp=self.tcfg.amp)
        self.ckpt = CheckpointManager(cfg.run_dir)
        self.history = HistoryLogger(cfg.run_dir / "history.csv")

        self.start_epoch = 1
        self.best_score = -1.0

    def build_scheduler(self):
        """
        none     : 고정 learning rate (lr 그대로 유지)
        onecycle : warmup(5%) 후 cosine으로 감소 (매 step 갱신)
        """
        name = self.tcfg.scheduler

        if name == "none":
            # factor=1.0 → lr을 바꾸지 않는 scheduler
            # (step/get_last_lr/state_dict 코드를 그대로 쓰기 위해 객체는 유지)
            return torch.optim.lr_scheduler.ConstantLR(self.optimizer, factor=1.0, total_iters=0)

        if name == "onecycle":
            return torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=self.tcfg.lr,
                epochs=self.tcfg.epochs,
                steps_per_epoch=len(self.train_loader),
                pct_start=0.05,
            )

        raise ValueError(f"Unknown scheduler '{name}'. Choose from ['none', 'onecycle']")

    def resume(self, path):
        state = torch.load(path, map_location=self.device)

        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])

        self.start_epoch = state["epoch"] + 1
        self.best_score = state["best_score"]

        self.logger.info(
            f"Resumed from {path} "
            f"(epoch {state['epoch']}, best mIoU {self.best_score:.4f})"
        )

    def train_one_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0

        pbar = tqdm(self.train_loader, desc=f"[Epoch {epoch}] Train", leave=False)

        for imgs, masks in pbar:
            imgs = imgs.to(self.device, non_blocking=True)
            masks = masks.to(self.device, non_blocking=True)

            # forward
            self.optimizer.zero_grad(set_to_none=True)

            with torch.autocast(self.device.type, enabled=self.amp):
                logits = self.model(imgs)

            loss = self.criterion(logits.float(), masks)

            # backward
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

            # 기록
            total_loss += loss.item()
            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                lr=f"{self.scheduler.get_last_lr()[0]:.2e}",
            )

        return total_loss / len(self.train_loader)

    def save_val_metrics(self, epoch: int, val: dict, improved: bool):
        """
        val_metrics/epoch_XXX.json      : epoch마다 저장 (IoU / precision / recall / confusion matrix)
        best_val_metrics.json           : best mIoU 갱신 시 덮어쓰기
        best_val_confusion_matrix.png   : best mIoU 갱신 시 덮어쓰기
        """
        
        run_dir = self.cfg.run_dir

        save_metrics_json(run_dir / "val_metrics" / f"epoch_{epoch:03d}.json", val, epoch=epoch)

        if improved:
            save_metrics_json(run_dir / "best_val_metrics.json", val, epoch=epoch)
            plot_confusion_matrix(
                val["confusion_matrix"],
                run_dir / "best_val_confusion_matrix.png",
                title=f"Val Confusion Matrix (epoch {epoch}, mIoU {val['miou']:.4f})",
            )

    def fit(self):
        no_improve = 0

        for epoch in range(self.start_epoch, self.tcfg.epochs + 1):
            # 1. 학습 & 검증
            train_loss = self.train_one_epoch(epoch)
            val = self.evaluator.run(self.model, self.val_loader, desc=f"[Epoch {epoch}] Val")

            # 2. best 모델 저장 (val mIoU 기준)
            improved = val["miou"] > self.best_score

            if improved:
                self.best_score = val["miou"]
                no_improve = 0
                self.ckpt.save_best(self.model)
            else:
                no_improve += 1

            # 3. val mIoU / 클래스별 IoU를 JSON으로 저장
            self.save_val_metrics(epoch, val, improved)

            self.ckpt.save_last(
                self.model, self.optimizer, self.scheduler, self.scaler,
                epoch, self.best_score,
            )

            # 4. 기록
            self.history.log({
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val["loss"], 5),
                "val_miou": round(val["miou"], 5),
                "val_mean_precision": round(val["mean_precision"], 5),
                "val_mean_recall": round(val["mean_recall"], 5),
                "val_pixel_acc": round(val["pixel_acc"], 5),
                "lr": self.scheduler.get_last_lr()[0],
            })

            self.logger.info(
                f"[Epoch {epoch:3d}] "
                f"train_loss {train_loss:.4f} | "
                f"val_loss {val['loss']:.4f} | "
                f"val_mIoU {val['miou']:.4f} | "
                f"val_acc {val['pixel_acc']:.4f}"
                + ("  * best" if improved else "")
            )

            # 5. early stopping
            if no_improve >= self.tcfg.patience:
                self.logger.info(
                    f"Early stopping at epoch {epoch} "
                    f"(best val mIoU {self.best_score:.4f})"
                )
                break

        return self.best_score
