import csv

import numpy as np
import torch
from tqdm.auto import tqdm

from src.metrics.eer import compute_eer_percent
from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer


class Inferencer(BaseTrainer):
    """
    Inferencer (Like Trainer but for Inference) class

    The class is used to process data without
    the need of optimizers, writers, etc.
    Required to evaluate the model on the dataset, save predictions, etc.
    """

    def __init__(
        self,
        model,
        config,
        device,
        dataloaders,
        save_path,
        metrics=None,
        batch_transforms=None,
        skip_model_load=False,
    ):
        """
        Initialize the Inferencer.

        Args:
            model (nn.Module): PyTorch model.
            config (DictConfig): run config containing inferencer config.
            device (str): device for tensors and model.
            dataloaders (dict[DataLoader]): dataloaders for different
                sets of data.
            save_path (str): path to save model predictions and other
                information.
            metrics (dict): dict with the definition of metrics for
                inference (metrics[inference]). Each metric is an instance
                of src.metrics.BaseMetric.
            batch_transforms (dict[nn.Module] | None): transforms that
                should be applied on the whole batch. Depend on the
                tensor name.
            skip_model_load (bool): if False, require the user to set
                pre-trained checkpoint path. Set this argument to True if
                the model desirable weights are defined outside of the
                Inferencer Class.
        """
        assert (
            skip_model_load or config.inferencer.get("from_pretrained") is not None
        ), "Provide checkpoint or set skip_model_load=True"

        self.config = config
        self.cfg_trainer = self.config.inferencer

        self.device = device

        self.model = model
        self.batch_transforms = batch_transforms

        self.evaluation_dataloaders = {k: v for k, v in dataloaders.items()}
        self.save_path = save_path

        self.metrics = metrics
        if self.metrics is not None:
            self.evaluation_metrics = MetricTracker(
                *[m.name for m in self.metrics["inference"]],
                writer=None,
            )
        else:
                self.evaluation_metrics = None

        if not skip_model_load:
            self._from_pretrained(config.inferencer.get("from_pretrained"))

    def run_inference(self):
        """
        Run inference on each partition.

        Returns:
            part_logs (dict): part_logs[part_name] contains logs
                for the part_name partition.
        """
        part_logs = {}
        for part, dataloader in self.evaluation_dataloaders.items():
            logs = self._inference_part(part, dataloader)
            part_logs[part] = logs
        return part_logs

    def process_batch(self, batch, metrics):
        """
        Run batch through the model and compute metrics.

        Args:
            batch (dict): dict-based batch containing the data from
                the dataloader.
            metrics (MetricTracker): MetricTracker object that computes
                and aggregates the metrics. The metrics depend on the type
                of the partition (train or inference).
        Returns:
            batch (dict): dict-based batch containing the data from
                the dataloader (possibly transformed via batch transform)
                and model outputs.
        """
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)

        outputs = self.model(**batch)
        batch.update(outputs)

        if metrics is not None:
            batch_size = batch["labels"].shape[0]
            for met in self.metrics["inference"]:
                value = met(**batch)
                if isinstance(value, torch.Tensor):
                    value = float(value.detach().cpu().item())
                metrics.update(met.name, float(value), n=batch_size)

        return batch

    def _inference_part(self, part, dataloader):
        """
        Run inference on a given partition and save predictions

        Args:
            part (str): name of the partition.
            dataloader (DataLoader): dataloader for the given partition.
        Returns:
            logs (dict): metrics, calculated on the partition.
        """

        self.is_train = False
        self.model.eval()

        if self.evaluation_metrics is not None:
            self.evaluation_metrics.reset()
        if self.save_path is not None:
            self.save_path.mkdir(exist_ok=True, parents=True)

        all_utt_ids = []
        all_scores = []
        all_labels = []

        with torch.no_grad():
            for _, batch in tqdm(
                enumerate(dataloader),
                desc=part,
                total=len(dataloader),
            ):
                batch = self.process_batch(
                    batch=batch,
                    metrics=self.evaluation_metrics,
                )

                scores = batch["scores"].detach().float().cpu()
                labels = batch["labels"].detach().cpu()
                all_utt_ids.extend(batch["utt_id"])
                all_scores.extend(scores.tolist())
                all_labels.extend(labels.tolist())

        self._validate_predictions(all_utt_ids, all_scores, dataloader)
        logs = (
            self.evaluation_metrics.result()
            if self.evaluation_metrics is not None
            else {}
        )
        eer_result = compute_eer_percent(np.asarray(all_scores), np.asarray(all_labels))
        logs["EER"] = eer_result["eer"]
        logs["EER_threshold"] = eer_result["threshold"]

        if self.save_path is not None:
            output_path = self.save_path / self.config.inferencer.output_filename
            self._write_csv(output_path, all_utt_ids, all_scores)
            logs["csv_path"] = str(output_path)

        return logs

    @staticmethod
    def _validate_predictions(utt_ids, scores, dataloader):
        if len(utt_ids) != len(dataloader.dataset):
            raise RuntimeError(
                f"Prediction count mismatch: {len(utt_ids)} vs "
                f"{len(dataloader.dataset)}"
            )
        if len(set(utt_ids)) != len(utt_ids):
            raise RuntimeError("Duplicated utterance IDs in predictions")
        if len(scores) != len(utt_ids):
            raise RuntimeError("Scores and utterance IDs have different lengths")
        if not np.isfinite(np.asarray(scores, dtype=np.float64)).all():
            raise RuntimeError("Scores contain NaN or Inf")

    @staticmethod
    def _write_csv(output_path, utt_ids, scores):
        with output_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerows(
                (utt_id, f"{float(score):.6f}")
                for utt_id, score in zip(utt_ids, scores)
            )
