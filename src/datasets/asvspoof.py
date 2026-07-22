import logging
import random
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

SPOOF_LABEL = 0
BONAFIDE_LABEL = 1
LABEL_TO_INDEX = {
    "spoof": SPOOF_LABEL,
    "bonafide": BONAFIDE_LABEL,
}

logger = logging.getLogger(__name__)


class ASVSpoofDataset(Dataset):
    def __init__(
        self,
        audio_dir,
        protocol_path,
        sample_rate=16000,
        n_fft=1724,
        hop_length=130,
        num_frames=600,
        random_crop=False,
        limit=None,
        shuffle_index=False,
        index_seed=42,
        balanced_subset=False,
        validate_audio_files=True,
        instance_transforms=None,
    ):
        self.audio_dir = Path(audio_dir)
        self.protocol_path = Path(protocol_path)
        self.sample_rate = sample_rate
        self.target_num_samples = n_fft + hop_length * (num_frames - 1)
        self.random_crop = random_crop
        self.instance_transforms = instance_transforms

        if not self.audio_dir.exists():
            raise FileNotFoundError(f"Audio directory does not exist: {self.audio_dir}")
        if not self.protocol_path.exists():
            raise FileNotFoundError(f"Protocol file does not exist: {self.protocol_path}")

        index = self._read_protocol(self.protocol_path, self.audio_dir)
        rng = random.Random(index_seed)
        if shuffle_index:
            rng.shuffle(index)
        if limit is not None:
            index = self._limit_index(index, limit, balanced_subset, rng)

        if validate_audio_files:
            self._validate_audio_paths(index)

        self._index = index
        self.label_counts = Counter(record["label"] for record in self._index)
        self.num_spoof = self.label_counts.get(SPOOF_LABEL, 0)
        self.num_bonafide = self.label_counts.get(BONAFIDE_LABEL, 0)

        logger.info(
            "Loaded %d ASVspoof records from %s: spoof=%d, bonafide=%d",
            len(self._index),
            self.protocol_path,
            self.num_spoof,
            self.num_bonafide,
        )

    @property
    def labels(self):
        return [record["label"] for record in self._index]

    def __len__(self):
        return len(self._index)

    def __getitem__(self, index):
        record = self._index[index]
        waveform = self._load_audio(record["path"], record["utt_id"])
        waveform = self._fix_length(waveform, record["utt_id"])

        if not torch.isfinite(waveform).all():
            raise ValueError(f"Audio contains NaN or Inf for utterance {record['utt_id']}")

        item = {
            "audio": waveform,
            "labels": int(record["label"]),
            "utt_id": record["utt_id"],
        }
        return self._apply_instance_transforms(item)

    @staticmethod
    def _read_protocol(protocol_path, audio_dir):
        records = []
        utt_ids = set()

        with protocol_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                line = line.strip()
                if not line:
                    continue

                fields = line.split()
                if len(fields) != 5:
                    raise ValueError(
                        f"Protocol line {line_number} in {protocol_path} has "
                        f"{len(fields)} fields, expected 5"
                    )

                speaker_id, utt_id, unused, attack_id, label_name = fields
                if label_name not in LABEL_TO_INDEX:
                    raise ValueError(
                        f"Unknown label '{label_name}' for utterance {utt_id} "
                        f"in {protocol_path}:{line_number}"
                    )
                if utt_id in utt_ids:
                    raise ValueError(
                        f"Duplicated utterance ID '{utt_id}' in {protocol_path}"
                    )

                utt_ids.add(utt_id)
                records.append(
                    {
                        "speaker_id": speaker_id,
                        "utt_id": utt_id,
                        "unused": unused,
                        "attack_id": attack_id,
                        "label": LABEL_TO_INDEX[label_name],
                        "path": audio_dir / f"{utt_id}.flac",
                    }
                )

        if not records:
            raise ValueError(f"No records were read from protocol: {protocol_path}")

        return records

    @staticmethod
    def _limit_index(index, limit, balanced_subset, rng):
        if limit <= 0:
            raise ValueError(f"limit must be positive or None, got {limit}")

        if not balanced_subset:
            return index[:limit]

        by_label = {
            SPOOF_LABEL: [record for record in index if record["label"] == SPOOF_LABEL],
            BONAFIDE_LABEL: [
                record for record in index if record["label"] == BONAFIDE_LABEL
            ],
        }
        if not by_label[SPOOF_LABEL] or not by_label[BONAFIDE_LABEL]:
            raise ValueError("Balanced subset requires both spoof and bonafide samples")

        half = limit // 2
        selected = by_label[SPOOF_LABEL][:half] + by_label[BONAFIDE_LABEL][:half]
        selected_ids = {record["utt_id"] for record in selected}

        for record in index:
            if len(selected) >= limit:
                break
            if record["utt_id"] not in selected_ids:
                selected.append(record)
                selected_ids.add(record["utt_id"])

        rng.shuffle(selected)
        return selected[:limit]

    @staticmethod
    def _validate_audio_paths(index):
        missing = [
            (record["utt_id"], record["path"])
            for record in index
            if not record["path"].exists()
        ]
        if missing:
            details = ", ".join(f"{utt_id}: {path}" for utt_id, path in missing[:5])
            raise FileNotFoundError(f"Missing FLAC files: {details}")

    def _load_audio(self, path, utt_id):
        try:
            import soundfile as sf
        except ImportError as error:
            raise ImportError("Install soundfile to load ASVspoof FLAC files") from error

        waveform, sample_rate = sf.read(path, dtype="float32", always_2d=False)
        if sample_rate != self.sample_rate:
            raise ValueError(
                f"Unexpected sample rate for utterance {utt_id}: "
                f"{sample_rate}, expected {self.sample_rate}"
            )

        waveform = torch.as_tensor(waveform, dtype=torch.float32)
        if waveform.ndim == 2:
            waveform = waveform.mean(dim=-1)
        if waveform.ndim != 1:
            raise ValueError(
                f"Expected mono waveform for utterance {utt_id}, got shape "
                f"{tuple(waveform.shape)}"
            )
        return waveform

    def _fix_length(self, waveform, utt_id):
        if waveform.ndim != 1:
            raise ValueError(
                f"Expected 1D waveform before length fix for utterance {utt_id}"
            )

        num_samples = waveform.shape[0]
        if num_samples >= self.target_num_samples:
            max_start = num_samples - self.target_num_samples
            start = random.randint(0, max_start) if self.random_crop else 0
            return waveform[start : start + self.target_num_samples].contiguous()

        return F.pad(waveform, (0, self.target_num_samples - num_samples))

    def _apply_instance_transforms(self, item):
        if self.instance_transforms is None:
            return item
        for transform_name, transform in self.instance_transforms.items():
            item[transform_name] = transform(item[transform_name])
        return item
