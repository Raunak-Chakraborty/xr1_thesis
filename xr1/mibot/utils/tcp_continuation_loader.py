"""Reuse the production packing and deterministic augmentation of frozen TCP samples."""
import numpy as np
import torch
from torch.utils.data import Sampler

from mibot.utils import tcp_continuation_contract as c
from mibot.utils.tcp_continuation_replay import AUX, array_hash


class BoundedSampler(Sampler):
    def __init__(self, positions):
        c.parent.require(positions.shape == (c.DRAWS,) and positions.dtype == np.dtype("<i8")
                         and 0 <= positions.min() <= positions.max() < c.POPULATION, "Wrong bounded replay")
        self.positions = positions

    def __len__(self):
        return len(self.positions)

    def __iter__(self):
        return iter(self.positions.tolist())

    def set_epoch(self, epoch):
        c.parent.require(epoch == 0, "Continuation loader cannot reshuffle or wrap")


class LabeledDataset:
    def __init__(self, dataset, fields):
        self.dataset, self.fields = dataset, fields

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, position):
        row = dict(self.dataset[position])
        identity = self.dataset.samples.indices[position]
        row[AUX] = self.fields[identity, [0, 1, 2, 3, 4, 6, 7]].copy()
        return row


class LabeledCollator:
    def __init__(self, collate):
        self.collate = collate

    def __call__(self, samples):
        plain = [dict(sample) for sample in samples]
        fields = torch.from_numpy(np.stack([sample.pop(AUX) for sample in plain]))
        batch = self.collate(plain)
        batch[AUX] = fields
        return batch


def attach(dm, positions, fields, coverage):
    dm.setup("fit")
    original = dm.train_set
    global_ids = np.asarray(original.samples.indices)
    c.parent.require(len(original) == c.POPULATION and fields.shape == (289703, 8)
                     and np.isfinite(fields).all()
                     and np.isin(fields[:, [0, 1, 5]], [0, 1]).all()
                     and np.isin(fields[:, 6:8], np.arange(31)).all()
                     and (fields[fields[:, 0] == 1, 6:8] >= 8).all()
                     and np.allclose(np.linalg.norm(fields[:, 2:5], axis=1), (fields[:, 2:5] != 0).any(1))
                     and array_hash(fields, "<f4") == coverage["fields_sha256"]
                     and array_hash(positions) == coverage["position_sha256"]
                     and array_hash(global_ids[positions]) == coverage["global_sha256"],
                     "Live dataset and bounded replay identities differ")
    # Compare every original parent-table position, independently of bounded child draws.
    frozen = c.parent.SCHEDULE / "sample_global_indices.npy"
    c.parent.require(c.parent.sha(frozen) == c.parent.SCHEDULE_SHA
                     and np.array_equal(global_ids, np.load(frozen, allow_pickle=False, mmap_mode="r")),
                     "Historical population drift")
    dm.tcp_continuation_sampler = BoundedSampler(positions)
    dm.train_set = LabeledDataset(original, fields)
    dm.collate_fn = LabeledCollator(dm.collate_fn)
