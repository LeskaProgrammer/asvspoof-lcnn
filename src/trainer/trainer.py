import torch
from tqdm.auto import tqdm

from src.metrics.eer import compute_eer_percent
from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer


class Trainer(BaseTrainer):
    """
    Trainer class. Defines the logic of batch logging and processing.
    """

    def process_batch(self, batch, metrics: MetricTracker):
        """
        Run batch through the model, compute metrics, compute loss,
        and do training step (during training stage).

        The function expects that criterion aggregates all losses
        (if there are many) into a single one defined in the 'loss' key.

        Args:
            batch (dict): dict-based batch containing the data from
                the dataloader.
            metrics (MetricTracker): MetricTracker object that computes
                and aggregates the metrics. The metrics depend on the type of
                the partition (train or inference).
        Returns:
            batch (dict): dict-based batch containing the data from
                the dataloader (possibly transformed via batch transform),
                model outputs, and losses.
        """
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)

        metric_funcs = self.metrics["inference"]
        if self.is_train:
            metric_funcs = self.metrics["train"]
            self.optimizer.zero_grad(set_to_none=True)

        outputs = self.model(**batch)
        batch.update(outputs)

        all_losses = self.criterion(**batch)
        batch.update(all_losses)

        if self.is_train:
            batch["loss"].backward()
            self._clip_grad_norm()
            self.optimizer.step()

        if not isinstance(metrics, (list, tuple)):
            metrics = (metrics,)

        batch_size = batch["labels"].shape[0]
        for loss_name in self.config.writer.loss_names:
            value = batch[loss_name].item()
            for metric_tracker in metrics:
                metric_tracker.update(loss_name, value, n=batch_size)

        for met in metric_funcs:
            value = self._to_float(met(**batch))
            for metric_tracker in metrics:
                metric_tracker.update(met.name, value, n=batch_size)
        return batch

    def _evaluation_epoch(self, epoch, part, dataloader):
        self.is_train = False
        self.model.eval()
        self.evaluation_metrics.reset()
        all_scores = []
        all_labels = []
        all_predictions = []
        last_batch = None
        last_batch_idx = 0

        with torch.no_grad():
            for batch_idx, batch in tqdm(
                enumerate(dataloader),
                desc=part,
                total=len(dataloader),
            ):
                batch = self.process_batch(
                    batch,
                    metrics=self.evaluation_metrics,
                )
                last_batch = batch
                last_batch_idx = batch_idx

                if "scores" in batch:
                    all_scores.append(batch["scores"].detach().float().cpu())
                    all_labels.append(batch["labels"].detach().cpu())
                    all_predictions.append(
                        batch["logits"].argmax(dim=1).detach().cpu()
                    )

            self.writer.set_step(epoch * self.epoch_len, part)
            self._log_scalars(self.evaluation_metrics)

            logs = self.evaluation_metrics.result()
            if all_scores:
                scores = torch.cat(all_scores)
                labels = torch.cat(all_labels)
                predictions = torch.cat(all_predictions)
                eer_result = compute_eer_percent(
                    scores.numpy(),
                    labels.numpy(),
                )
                eer_flipped_result = compute_eer_percent(
                    (-scores).numpy(),
                    labels.numpy(),
                )
                diagnostics = self._score_diagnostics(scores, labels, predictions)
                logs["EER"] = eer_result["eer"]
                logs["EER_threshold"] = eer_result["threshold"]
                logs["EER_flipped"] = eer_flipped_result["eer"]
                logs["EER_flipped_threshold"] = eer_flipped_result["threshold"]
                logs.update(diagnostics)
                self.writer.add_scalar("EER", eer_result["eer"])
                self.writer.add_scalar("EER_threshold", eer_result["threshold"])
                self.writer.add_scalar("EER_flipped", eer_flipped_result["eer"])
                self.writer.add_scalar(
                    "EER_flipped_threshold",
                    eer_flipped_result["threshold"],
                )
                for key, value in diagnostics.items():
                    self.writer.add_scalar(key, value)

            if last_batch is not None:
                self._log_batch(last_batch_idx, last_batch, part)

        return logs

    @staticmethod
    def _to_float(value):
        if isinstance(value, torch.Tensor):
            return float(value.detach().cpu().item())
        return float(value)

    @staticmethod
    def _score_diagnostics(scores, labels, predictions):
        bonafide_mask = labels == 1
        spoof_mask = labels == 0
        diagnostics = {
            "pred_bonafide_rate": float((predictions == 1).float().mean().item()),
            "confusion_spoof_spoof": int(
                ((labels == 0) & (predictions == 0)).sum().item()
            ),
            "confusion_spoof_bonafide": int(
                ((labels == 0) & (predictions == 1)).sum().item()
            ),
            "confusion_bonafide_spoof": int(
                ((labels == 1) & (predictions == 0)).sum().item()
            ),
            "confusion_bonafide_bonafide": int(
                ((labels == 1) & (predictions == 1)).sum().item()
            ),
        }
        confusion_total = sum(
            value
            for key, value in diagnostics.items()
            if key.startswith("confusion_")
        )
        if confusion_total != labels.numel():
            raise RuntimeError(
                f"Confusion matrix count mismatch: {confusion_total} vs "
                f"{labels.numel()}"
            )

        for name, mask in [
            ("bonafide", bonafide_mask),
            ("spoof", spoof_mask),
        ]:
            class_scores = scores[mask]
            if class_scores.numel() == 0:
                diagnostics[f"{name}_score_mean"] = float("nan")
                diagnostics[f"{name}_score_std"] = float("nan")
            else:
                diagnostics[f"{name}_score_mean"] = float(class_scores.mean().item())
                diagnostics[f"{name}_score_std"] = float(
                    class_scores.std(unbiased=False).item()
                )

        return diagnostics

    def _log_batch(self, batch_idx, batch, mode="train"):
        """
        Log data from batch. Calls self.writer.add_* to log data
        to the experiment tracker.

        Args:
            batch_idx (int): index of the current batch.
            batch (dict): dict-based batch after going through
                the 'process_batch' function.
            mode (str): train or inference. Defines which logging
                rules to apply.
        """
        if mode == "train":
            pass
        else:
            pass
