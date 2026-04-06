from __future__ import annotations

from typing import Any

import torch


def _batch_accuracy_from_probs(y_prob: torch.Tensor, y_true: torch.Tensor) -> float:
	y_pred = (y_prob >= 0.5).float().view(-1)
	y_true = y_true.float().view(-1)
	correct = (y_pred == y_true).sum().item()
	total = y_true.numel()
	return correct / total if total > 0 else 0.0


def train_one_epoch(
	model: torch.nn.Module,
	dataloader: torch.utils.data.DataLoader,
	criterion: torch.nn.Module,
	optimizer: torch.optim.Optimizer,
	device: torch.device,
	gradient_clip_norm: float | None = None,
) -> dict[str, Any]:
	model.train()
	running_loss = 0.0
	running_acc = 0.0
	n_batches = 0

	for x_batch, y_batch in dataloader:
		x_batch = x_batch.to(device)
		y_batch = y_batch.to(device)

		optimizer.zero_grad(set_to_none=True)
		y_prob = model(x_batch)
		loss = criterion(y_prob, y_batch)
		loss.backward()

		if gradient_clip_norm is not None and gradient_clip_norm > 0:
			torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=gradient_clip_norm)

		optimizer.step()

		running_loss += loss.item()
		running_acc += _batch_accuracy_from_probs(y_prob.detach(), y_batch)
		n_batches += 1

	if n_batches == 0:
		return {"loss": 0.0, "accuracy": 0.0}

	return {
		"loss": running_loss / n_batches,
		"accuracy": running_acc / n_batches,
	}


@torch.no_grad()
def validate_one_epoch(
	model: torch.nn.Module,
	dataloader: torch.utils.data.DataLoader,
	criterion: torch.nn.Module,
	device: torch.device,
) -> dict[str, Any]:
	model.eval()
	running_loss = 0.0
	running_acc = 0.0
	n_batches = 0

	for x_batch, y_batch in dataloader:
		x_batch = x_batch.to(device)
		y_batch = y_batch.to(device)

		y_prob = model(x_batch)
		loss = criterion(y_prob, y_batch)

		running_loss += loss.item()
		running_acc += _batch_accuracy_from_probs(y_prob, y_batch)
		n_batches += 1

	if n_batches == 0:
		return {"loss": 0.0, "accuracy": 0.0}

	return {
		"loss": running_loss / n_batches,
		"accuracy": running_acc / n_batches,
	}
