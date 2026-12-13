"""Training-only raw context carried through the original packing pipeline."""
from copy import deepcopy

import numpy as np
import torch
from mmengine import DATASETS

from mibot.data.datamodule.doosan_joint_datamodule import DoosanJointExpandedDataModule
from mibot.data.datasets.doosan_joint_dataset import DoosanJointExpandedDataset
from mibot.utils import joint_fk_contract as c
from mibot.utils.joint_fk_replay import BoundedSampler
from mibot.utils.joint_fk_loss import AUX



class DoosanJointFKDataset(DoosanJointExpandedDataset):
    def _training_payload(self, payload, index, traj, frame, raw):
        anchor = self.samples.indices[index]
        episode = self._record(self.samples[index]["file"])
        if not hasattr(self, "_episode_ids"):
            self._episode_ids = {row["global_offset"]: i for i, row in enumerate(self._frozen.records.values())}
        payload.update(
            fk_observation_q_rad=torch.tensor(traj["proprios"]["joint_pos"][frame], dtype=torch.float64),
            fk_target_delta_rad=torch.from_numpy(np.asarray(raw[[h - 1 for h in c.HORIZONS], :6], dtype=np.float64)),
            fk_sample_identity=torch.tensor((index, anchor, self._episode_ids[episode["global_offset"]], frame),
                                            dtype=torch.int64),
        )
        return payload


@DATASETS.register_module()
class DoosanJointFKDataModule(DoosanJointExpandedDataModule):
    def setup(self, stage=None):
        if stage in (None, "fit") and self.train_set is None:
            if int(self.params.max_steps) != c.PARENT_DATA_STEPS or self.batch_size != c.BATCH:
                raise RuntimeError("Continuation dataset requires the full parent population horizon")
            dataset = DoosanJointFKDataset(deepcopy(self.params))
            if len(dataset) != c.POPULATION or dataset.max_samples != c.POPULATION:
                raise RuntimeError("Continuation dataset population differs from the frozen parent")
            self.train_set = dataset

    def _replay_sampler(self, sampler):
        if (len(self.train_set), self.resume_step, int(self.params.max_steps), self.batch_size,
                sampler.num_replicas, sampler.rank, sampler.seed) != (c.POPULATION, 0, c.PARENT_DATA_STEPS, c.BATCH, 1, 0, 42):
            raise RuntimeError("Unexpected continuation loader topology")
        return BoundedSampler(self.train_set)
