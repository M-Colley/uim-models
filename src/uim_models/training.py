"""
Training with `lightning`, from a TOML configuration.

Deviations from the papers (UMSI "Training details", MD-SEM Section 6.2):
AdamW instead of Adam (UMSI; MD-SEM names no optimizer), training on UEyes only
(no SALICON or SALICON-MD pretraining, no 160 SALICON images per epoch), and no
one-epoch encoder freeze, since the encoder is frozen by default. The papers
fine-tune with a learning rate of 1e-4, divided by 10 every 3 epochs. Here the
decoder starts from random weights, so the rate follows a cosine to zero over
all epochs. The batch size of 8 follows both papers.
UMSI is trained on importance annotations; here its target is the UEyes heatmap
of `duration` (default 7 s). MD-SEM predicts 0.5, 3, and 5 s; UEyes has 1, 3,
and 7 s.

`docs/training.md` describes how the settings are chosen.
"""

import json
import tomllib
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path
from typing import Any

import lightning
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader

from uim_models.data import data_dir
from uim_models.losses import cc, importance_loss, multi_duration_loss
from uim_models.models import Encoder, ImportanceModel, MultiDurationModel
from uim_models.repro import seed_everything, write_environment
from uim_models.ueyes import DURATIONS, SIZE, Gaze, UEyes

DEFAULTS = {
    "encoder": "dinov2",
    "train_blocks": 0,
    "pretrained": True,
    "size": SIZE,
    "batch_size": 8,
    "lr": 3e-4,
    "epochs": 10,
    "duration": 7,  # target of the importance model
    "nss_weight": 1.0,  # multi-duration model
    "search": {},  # settings to compare on the validation images, with their values
}
REQUIRED = {"model", "data", "split", "offsets", "seeds"}


def load_config(path: Path) -> dict:
    with Path(path).open("rb") as f:
        raw = tomllib.load(f)
    unknown = (raw.keys() | raw.get("search", {}).keys()) - DEFAULTS.keys() - REQUIRED
    missing = REQUIRED - raw.keys()
    if unknown or missing:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}, missing {sorted(missing)}")
    return DEFAULTS | raw


@cache
def load_items(root: Path, split: Path, offsets: Path, size: int) -> dict[str, Any]:
    """
    Training and validation items in memory, about 2 MB each at the default size.

    Preparing an item takes longer than training on it. All runs of one process
    share the items.
    """
    gaze = Gaze(root, offsets)
    items = {}
    with ThreadPoolExecutor(8) as pool:
        for subset in ("train", "val"):
            data = UEyes(gaze, split, subset, size)
            items[subset] = list(pool.map(data.__getitem__, range(len(data))))
    return items


class Module(lightning.LightningModule):
    """A model with its loss. The state dict omits the frozen weights of the encoder."""

    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        encoder = Encoder(config["encoder"], config["train_blocks"], config["pretrained"])
        kinds = {"importance": ImportanceModel, "multi_duration": MultiDurationModel}
        self.model = kinds[config["model"]](encoder)
        self.durations = (config["duration"],) if config["model"] == "importance" else DURATIONS
        self.strict_loading = False

    def state_dict(self, *args, **kwargs):
        frozen = {name for name, p in self.named_parameters() if not p.requires_grad}
        state = super().state_dict(*args, **kwargs)
        return {name: value for name, value in state.items() if name not in frozen}

    def forward(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor | None]:
        return self.model(batch["image"] / 255, batch["mask"])

    def _loss(self, batch: dict, stage: str) -> torch.Tensor:
        pred, logits = self(batch)
        keep = [DURATIONS.index(d) for d in self.durations]
        target, mask = batch["heatmaps"][:, keep], batch["mask"]
        if logits is None:
            fixations = batch["fixations"][:, keep]
            loss = multi_duration_loss(pred, target, fixations, mask, self.config["nss_weight"])
        else:
            loss = importance_loss(pred, target, mask, logits, batch["category"])
        values = {f"{stage}_loss": loss, f"{stage}_cc": cc(pred, target, mask).mean()}
        self.log_dict(values, on_step=False, on_epoch=True, batch_size=len(pred), prog_bar=True)
        return loss

    def training_step(self, batch, batch_idx):
        return self._loss(batch, "train")

    def on_train_epoch_end(self):
        if not self.trainer.callback_metrics["train_loss"].isfinite():
            raise FloatingPointError(f"the loss is not finite in epoch {self.current_epoch}")

    def validation_step(self, batch, batch_idx):
        self._loss(batch, "val")

    def configure_optimizers(self):
        params = [p for p in self.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=self.config["lr"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.config["epochs"]
        )
        return {"optimizer": optimizer, "lr_scheduler": scheduler}


def fit(config: dict, run_dir: Path, seed: int) -> float:
    """
    Train one seed into `run_dir` and return the best validation CC.

    `checkpoints/best.ckpt` holds the weights of the epoch with this CC. A rerun
    resumes from `checkpoints/last.ckpt`, or returns the CC of a finished run.
    Resumed runs are not bit-identical to uninterrupted ones, because the
    shuffling restarts from the seed.
    """
    run_dir = Path(run_dir)
    settings = {key: value for key, value in config.items() if key != "search"} | {"seed": seed}
    record, done = run_dir / "config.json", run_dir / "done.json"
    if record.exists():
        old = json.loads(record.read_text(encoding="utf-8"))
        changed = sorted(k for k in old.keys() | settings if old.get(k) != settings.get(k))
        if changed:
            raise ValueError(f"{run_dir} was trained with other values of {changed}")
    if done.exists():
        return json.loads(done.read_text(encoding="utf-8"))["val_cc"]
    seed_everything(seed)
    paths = data_dir() / config["data"], Path(config["split"]), Path(config["offsets"])
    items = load_items(*paths, config["size"])
    order = torch.Generator().manual_seed(seed)
    logger = CSVLogger(run_dir, name="logs")
    write_environment(Path(logger.log_dir) / "environment.json")
    record.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    best = ModelCheckpoint(
        run_dir / "checkpoints",
        filename="best",
        monitor="val_cc",
        mode="max",
        save_weights_only=True,
        enable_version_counter=False,
    )
    last = ModelCheckpoint(run_dir / "checkpoints", filename="last", enable_version_counter=False)
    trainer = lightning.Trainer(
        deterministic=True,
        max_epochs=config["epochs"],
        devices=1,
        logger=logger,
        callbacks=[best, last],
        enable_model_summary=False,
        enable_progress_bar=False,  # `logs/*/metrics.csv` gets one row per epoch
        num_sanity_val_steps=0,
    )
    path = run_dir / "checkpoints" / "last.ckpt"
    resume = path if path.exists() else None
    trainer.fit(
        Module(config),
        DataLoader(items["train"], config["batch_size"], shuffle=True, generator=order),
        DataLoader(items["val"], config["batch_size"]),
        ckpt_path=resume,
        weights_only=True,
    )
    val_cc = float(best.state_dict()["best_model_score"])
    done.write_text(json.dumps({"val_cc": val_cc}) + "\n", encoding="utf-8")
    path.unlink()  # Only a resume needs the state of the optimizer.
    print(f"{run_dir}: validation CC {val_cc:.4f}", flush=True)
    return val_cc


def load_run(run_dir: Path) -> Module:
    """The model of the best checkpoint in evaluation mode."""
    config = json.loads((Path(run_dir) / "config.json").read_text(encoding="utf-8"))
    module = Module(config)
    path = Path(run_dir) / "checkpoints" / "best.ckpt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    missing, unexpected = module.load_state_dict(state["state_dict"], strict=False)
    trained = module.state_dict().keys()
    if unexpected or trained & set(missing):
        raise ValueError(f"{run_dir}: the checkpoint does not match the model")
    return module.eval()
