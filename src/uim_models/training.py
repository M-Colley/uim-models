"""
Training with `lightning`, from a TOML configuration.

Deviations from the papers (UMSI "Training details", MD-SEM Section 6.2):
AdamW instead of Adam (UMSI; MD-SEM names no optimizer), training on UEyes only
(no SALICON or SALICON-MD pretraining, no 160 SALICON images per epoch), and no
one-epoch encoder freeze, since the encoder is frozen by default. The papers
fine-tune with a learning rate of 1e-4, divided by 10 every 3 epochs. Here the
decoder starts from random weights, so the rate follows a cosine over
`schedule_epochs`. Choose `lr` on the validation split. The batch size of 8
follows both papers.
UMSI is trained on importance annotations; here its target is the UEyes heatmap
of `duration` (default 7 s). MD-SEM predicts 0.5, 3, and 5 s; UEyes has 1, 3,
and 7 s.
"""

import json
import tomllib
from pathlib import Path

import lightning
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader

from uim_models.data import data_dir
from uim_models.losses import importance_loss, multi_duration_loss
from uim_models.models import Encoder, ImportanceModel, MultiDurationModel
from uim_models.repro import seed_everything, write_environment
from uim_models.ueyes import DURATIONS, SIZE, Gaze, UEyes, make_split

DEFAULTS = {
    "encoder": "dinov2",
    "train_blocks": 0,
    "pretrained": True,
    "size": SIZE,
    "batch_size": 8,
    "num_workers": 4,
    "lr": 3e-4,
    "schedule_epochs": 30,
    "max_epochs": 30,
    "patience": 8,
    "duration": 7,  # target of the importance model
    "nss_weight": 1.0,  # multi-duration model
}
REQUIRED = {"model", "data", "split", "seeds"}


def load_config(path: Path) -> dict:
    with Path(path).open("rb") as f:
        raw = tomllib.load(f)
    unknown = raw.keys() - DEFAULTS.keys() - REQUIRED
    missing = REQUIRED - raw.keys()
    if unknown or missing:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}, missing {sorted(missing)}")
    return DEFAULTS | raw


class Module(lightning.LightningModule):
    def __init__(self, config: dict, pretrained: bool | None = None):
        super().__init__()
        self.config = config
        pretrained = config["pretrained"] if pretrained is None else pretrained
        encoder = Encoder(config["encoder"], config["train_blocks"], pretrained)
        kinds = {"importance": ImportanceModel, "multi_duration": MultiDurationModel}
        self.model = kinds[config["model"]](encoder)
        self.durations = (config["duration"],) if config["model"] == "importance" else DURATIONS

    def _loss(self, batch: dict, stage: str) -> torch.Tensor:
        pred, probabilities = self.model(batch["image"], batch["mask"])
        keep = [DURATIONS.index(d) for d in self.durations]
        target, mask = batch["heatmaps"][:, keep], batch["mask"]
        if probabilities is None:
            fixations = batch["fixations"][:, keep]
            loss = multi_duration_loss(pred, target, fixations, mask, self.config["nss_weight"])
        else:
            loss = importance_loss(pred, target, mask, probabilities, batch["category"])
        self.log(f"{stage}_loss", loss, batch_size=len(pred), prog_bar=True)
        return loss

    def training_step(self, batch, batch_idx):
        return self._loss(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._loss(batch, "val")

    def configure_optimizers(self):
        params = [p for p in self.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=self.config["lr"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.config["schedule_epochs"]
        )
        return {"optimizer": optimizer, "lr_scheduler": scheduler}


def fit(config: dict, run_dir: Path, seed: int) -> None:
    """
    Train one seed into `run_dir`. A rerun resumes from `checkpoints/last.ckpt`.

    Resumed runs are not bit-identical to uninterrupted ones, because the
    shuffling restarts from the seed.
    """
    run_dir = Path(run_dir)
    record = json.dumps(config | {"seed": seed}, indent=2) + "\n"
    done = run_dir / "done.json"
    if done.exists() and done.read_text(encoding="utf-8") == record:
        print(f"{run_dir}: finished, skipped")
        return
    previous = run_dir / "config.json"
    if previous.exists():
        old = json.loads(previous.read_text(encoding="utf-8"))
        new = json.loads(record)
        changed = sorted(
            k for k in old.keys() | new.keys() if k != "max_epochs" and old.get(k) != new.get(k)
        )
        if changed:
            raise ValueError(f"{run_dir} was trained with other values of {changed}")
    seed_everything(seed)
    root, split = data_dir() / config["data"], Path(config["split"])
    if not split.exists():
        make_split(root, split)
    gaze = Gaze(root)

    def loader(name: str) -> DataLoader:
        return DataLoader(
            UEyes(gaze, split, name, config["size"]),
            batch_size=config["batch_size"],
            shuffle=name == "train",
            num_workers=config["num_workers"],
            generator=torch.Generator().manual_seed(seed),
        )

    logger = CSVLogger(run_dir, name="logs")
    write_environment(Path(logger.log_dir) / "environment.json")
    (run_dir / "config.json").write_text(record, encoding="utf-8")
    checkpoints = ModelCheckpoint(
        run_dir / "checkpoints",
        filename="best",
        monitor="val_loss",
        save_last=True,
        enable_version_counter=False,
    )
    trainer = lightning.Trainer(
        deterministic="warn",  # bilinear upsampling has no deterministic CUDA gradient
        max_epochs=config["max_epochs"],
        devices=1,
        logger=logger,
        callbacks=[checkpoints, EarlyStopping("val_loss", patience=config["patience"])],
        enable_model_summary=False,
        log_every_n_steps=10,
    )
    last = run_dir / "checkpoints" / "last.ckpt"
    trainer.fit(
        Module(config),
        loader("train"),
        loader("val"),
        ckpt_path=last if last.exists() else None,
        weights_only=True,
    )
    if not trainer.interrupted:
        done.write_text(record, encoding="utf-8")


def load_run(run_dir: Path) -> Module:
    """The model of the best checkpoint in evaluation mode."""
    config = json.loads((Path(run_dir) / "config.json").read_text(encoding="utf-8"))
    module = Module(config, pretrained=False)
    state = torch.load(Path(run_dir) / "checkpoints" / "best.ckpt", weights_only=True)
    module.load_state_dict(state["state_dict"])
    return module.eval()
