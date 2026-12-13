"""Use the baseline Doosan collator and replay loader with joint-only targets."""
from copy import deepcopy

from mmengine import DATASETS

from mibot.data.datamodule.doosan_datamodule import DoosanDataModule
from mibot.data.datasets.doosan_joint_dataset import DoosanJointExpandedDataset, DoosanJointJsonDataset


@DATASETS.register_module()
class DoosanJointDataModule(DoosanDataModule):
    def setup(self, stage=None):
        if stage in (None, "fit") and self.train_set is None:
            self.train_set = DoosanJointJsonDataset(deepcopy(self.params))


@DATASETS.register_module()
class DoosanJointExpandedDataModule(DoosanJointDataModule):
    def setup(self, stage=None):
        if stage in (None, "fit") and self.train_set is None:
            self.train_set = DoosanJointExpandedDataset(deepcopy(self.params))
