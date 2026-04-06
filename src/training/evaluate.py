from __future__ import annotations

from typing import Any

import numpy as np
import torch


@torch.no_grad()
def evaluate_model(
	model: torch.nn.Module,
	dataloader: torch.utils.data.DataLoader,
	criterion: torch.nn.Module,
	device: torch.device,
) -> dict[str, Any]:
	model.eval()

	losses: list[float] = []
	probs_list: list[np.ndarray] = []
	targets_list: list[np.ndarray] = []

	for x_batch, y_batch in dataloader:
		x_batch = x_batch.to(device)
		y_batch = y_batch.to(device)

		y_prob = model(x_batch)
		loss = criterion(y_prob, y_batch)
		losses.append(loss.item())

		probs_list.append(y_prob.detach().cpu().numpy().reshape(-1))
		targets_list.append(y_batch.detach().cpu().numpy().reshape(-1))

	if not probs_list:
		return {
			"loss": 0.0,
			"accuracy": 0.0,
			"y_true": np.array([], dtype=np.float32),
			"y_prob": np.array([], dtype=np.float32),
			"y_pred": np.array([], dtype=np.float32),
		}

	y_prob = np.concatenate(probs_list)
	y_true = np.concatenate(targets_list).astype(np.float32)
	y_pred = (y_prob >= 0.5).astype(np.float32)
	accuracy = float((y_pred == y_true).mean())

	return {
		"loss": float(np.mean(losses)),
		"accuracy": accuracy,
		"y_true": y_true,
		"y_prob": y_prob,
		"y_pred": y_pred,
	}
