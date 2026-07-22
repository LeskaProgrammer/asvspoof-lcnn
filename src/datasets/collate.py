import torch


def collate_fn(dataset_items: list[dict]):
    """
    Collate and pad fields in the dataset items.
    Converts individual items into a batch.

    Args:
        dataset_items (list[dict]): list of objects from
            dataset.__getitem__.
    Returns:
        result_batch (dict[Tensor]): dict, containing batch-version
            of the tensors.
    """

    if "audio" in dataset_items[0]:
        audio_shapes = {tuple(item["audio"].shape) for item in dataset_items}
        if len(audio_shapes) != 1:
            raise ValueError(f"All waveforms must have the same shape, got {audio_shapes}")

        audios = torch.stack([item["audio"] for item in dataset_items], dim=0)
        labels = torch.tensor(
            [item["labels"] for item in dataset_items],
            dtype=torch.long,
        )
        utt_ids = [item["utt_id"] for item in dataset_items]

        return {
            "audio": audios,
            "labels": labels,
            "utt_id": utt_ids,
        }

    result_batch = {
        "data_object": torch.vstack([elem["data_object"] for elem in dataset_items]),
        "labels": torch.tensor(
            [elem["labels"] for elem in dataset_items],
            dtype=torch.long,
        ),
    }
    return result_batch
