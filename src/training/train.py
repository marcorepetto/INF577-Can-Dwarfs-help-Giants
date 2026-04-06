from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

from ..data.load import load_npy_data
from ..models.architecture import build_model
from ..models.losses import build_loss
from ..training.evaluate import evaluate_model
from ..training.loops import train_one_epoch, validate_one_epoch


def _load_yaml(path: str | Path) -> dict[str, Any]:
	with open(path, "r", encoding="utf-8") as f:
		return yaml.safe_load(f)


def _split_indices(
	y: np.ndarray,
	train_size: float,
	val_size: float,
	test_size: float,
	random_state: int = 42,
	shuffle: bool = True,
	stratify: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	if not np.isclose(train_size + val_size + test_size, 1.0):
		raise ValueError("train_size + val_size + test_size must be 1.0")

	n = len(y)
	indices = np.arange(n)
	rng = np.random.default_rng(random_state)

	if not stratify:
		if shuffle:
			rng.shuffle(indices)
		n_train = int(n * train_size)
		n_val = int(n * val_size)
		train_idx = indices[:n_train]
		val_idx = indices[n_train : n_train + n_val]
		test_idx = indices[n_train + n_val :]
		return train_idx, val_idx, test_idx

	train_parts: list[np.ndarray] = []
	val_parts: list[np.ndarray] = []
	test_parts: list[np.ndarray] = []

	for cls in np.unique(y):
		cls_idx = indices[y == cls]
		if shuffle:
			rng.shuffle(cls_idx)

		n_cls = len(cls_idx)
		n_train_cls = int(n_cls * train_size)
		n_val_cls = int(n_cls * val_size)

		train_parts.append(cls_idx[:n_train_cls])
		val_parts.append(cls_idx[n_train_cls : n_train_cls + n_val_cls])
		test_parts.append(cls_idx[n_train_cls + n_val_cls :])

	train_idx = np.concatenate(train_parts)
	val_idx = np.concatenate(val_parts)
	test_idx = np.concatenate(test_parts)

	if shuffle:
		rng.shuffle(train_idx)
		rng.shuffle(val_idx)
		rng.shuffle(test_idx)

	return train_idx, val_idx, test_idx


def _build_dataloader(
	x: np.ndarray,
	y: np.ndarray,
	batch_size: int,
	shuffle: bool,
	num_workers: int,
	pin_memory: bool,
) -> DataLoader:
	x_tensor = torch.tensor(x, dtype=torch.float32)
	y_tensor = torch.tensor(y, dtype=torch.float32)
	dataset = TensorDataset(x_tensor, y_tensor)
	return DataLoader(
		dataset,
		batch_size=batch_size,
		shuffle=shuffle,
		num_workers=num_workers,
		pin_memory=pin_memory,
	)


def train_model() -> dict[str, Any]:
	train_cfg = _load_yaml("configs/train.yaml")
	data_cfg = _load_yaml("configs/data.yaml")

	run_cfg = train_cfg["run"]
	tr_cfg = train_cfg["training"]
	opt_cfg = train_cfg["optimizer"]
	sch_cfg = train_cfg["scheduler"]
	es_cfg = train_cfg["early_stopping"]

	split_cfg = data_cfg["split"]

	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

	X, y = load_npy_data()
	y = y.astype(np.float32)

	train_idx, val_idx, test_idx = _split_indices(
		y=y,
		train_size=float(split_cfg["train_size"]),
		val_size=float(split_cfg["val_size"]),
		test_size=float(split_cfg["test_size"]),
		random_state=int(split_cfg.get("random_state", 42)),
		shuffle=bool(split_cfg.get("shuffle", True)),
		stratify=bool(split_cfg.get("stratify_by_target", True)),
	)

	train_loader = _build_dataloader(
		X[train_idx],
		y[train_idx],
		batch_size=int(tr_cfg["batch_size"]),
		shuffle=True,
		num_workers=int(tr_cfg.get("num_workers", 0)),
		pin_memory=bool(tr_cfg.get("pin_memory", False)),
	)
	val_loader = _build_dataloader(
		X[val_idx],
		y[val_idx],
		batch_size=int(tr_cfg["batch_size"]),
		shuffle=False,
		num_workers=int(tr_cfg.get("num_workers", 0)),
		pin_memory=bool(tr_cfg.get("pin_memory", False)),
	)
	test_loader = _build_dataloader(
		X[test_idx],
		y[test_idx],
		batch_size=int(tr_cfg["batch_size"]),
		shuffle=False,
		num_workers=int(tr_cfg.get("num_workers", 0)),
		pin_memory=bool(tr_cfg.get("pin_memory", False)),
	)

	model = build_model().to(device)
	criterion = build_loss("ce")

	opt_name = str(opt_cfg.get("name", "adamw")).lower()
	if opt_name == "adamw":
		optimizer = torch.optim.AdamW(
			model.parameters(),
			lr=float(opt_cfg["lr"]),
			weight_decay=float(opt_cfg.get("weight_decay", 0.0)),
			betas=tuple(opt_cfg.get("betas", [0.9, 0.999])),
			eps=float(opt_cfg.get("eps", 1e-8)),
		)
	elif opt_name == "adam":
		optimizer = torch.optim.Adam(
			model.parameters(),
			lr=float(opt_cfg["lr"]),
			weight_decay=float(opt_cfg.get("weight_decay", 0.0)),
			betas=tuple(opt_cfg.get("betas", [0.9, 0.999])),
			eps=float(opt_cfg.get("eps", 1e-8)),
		)
	else:
		raise ValueError(f"Unsupported optimizer '{opt_name}'.")

	scheduler = None
	if bool(sch_cfg.get("enabled", False)):
		sch_name = str(sch_cfg.get("name", "reduce_on_plateau")).lower()
		if sch_name != "reduce_on_plateau":
			raise ValueError(f"Unsupported scheduler '{sch_name}'.")
		scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
			optimizer,
			mode=str(sch_cfg.get("mode", "min")),
			factor=float(sch_cfg.get("factor", 0.5)),
			patience=int(sch_cfg.get("patience", 5)),
			min_lr=float(sch_cfg.get("min_lr", 1e-6)),
		)

	output_dir = Path(run_cfg["output_dir"])
	output_dir.mkdir(parents=True, exist_ok=True)
	best_path = output_dir / "best_model.pt"
	last_path = output_dir / "last_model.pt"

	epochs = int(tr_cfg["epochs"])
	grad_clip = float(tr_cfg.get("gradient_clip_norm", 0.0))

	es_enabled = bool(es_cfg.get("enabled", False))
	es_patience = int(es_cfg.get("patience", 10))
	es_min_delta = float(es_cfg.get("min_delta", 0.0))
	es_mode = str(es_cfg.get("mode", "min"))
	es_monitor = str(es_cfg.get("monitor", "val_loss"))

	history: list[dict[str, float]] = []
	best_metric = float("inf") if es_mode == "min" else -float("inf")
	best_state = None
	bad_epochs = 0

	for epoch in range(1, epochs + 1):
		train_metrics = train_one_epoch(
			model=model,
			dataloader=train_loader,
			criterion=criterion,
			optimizer=optimizer,
			device=device,
			gradient_clip_norm=grad_clip,
		)
		val_metrics = validate_one_epoch(
			model=model,
			dataloader=val_loader,
			criterion=criterion,
			device=device,
		)

		row = {
			"epoch": float(epoch),
			"train_loss": float(train_metrics["loss"]),
			"train_accuracy": float(train_metrics["accuracy"]),
			"val_loss": float(val_metrics["loss"]),
			"val_accuracy": float(val_metrics["accuracy"]),
		}
		history.append(row)

		if scheduler is not None:
			scheduler.step(float(val_metrics["loss"]))

		current = float(val_metrics["loss"] if es_monitor == "val_loss" else val_metrics["accuracy"])
		improved = (
			current < (best_metric - es_min_delta)
			if es_mode == "min"
			else current > (best_metric + es_min_delta)
		)

		if improved:
			best_metric = current
			bad_epochs = 0
			best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
			if bool(run_cfg.get("save_best_only", True)):
				torch.save(model.state_dict(), best_path)
		else:
			bad_epochs += 1

		print(
			f"Epoch {epoch:03d}/{epochs} | "
			f"train_loss={row['train_loss']:.4f} train_acc={row['train_accuracy']:.4f} | "
			f"val_loss={row['val_loss']:.4f} val_acc={row['val_accuracy']:.4f}"
		)

		if es_enabled and bad_epochs >= es_patience:
			print(f"Early stopping at epoch {epoch}.")
			break

	if bool(run_cfg.get("save_last", True)):
		torch.save(model.state_dict(), last_path)

	if bool(es_cfg.get("restore_best_weights", True)) and best_state is not None:
		model.load_state_dict(best_state)

	test_metrics = evaluate_model(model, test_loader, criterion, device)
	print(
		f"Test | loss={test_metrics['loss']:.4f} accuracy={test_metrics['accuracy']:.4f}"
	)

	return {
		"history": history,
		"test": {
			"loss": float(test_metrics["loss"]),
			"accuracy": float(test_metrics["accuracy"]),
		},
		"output_dir": str(output_dir),
	}


if __name__ == "__main__":
	train_model()
