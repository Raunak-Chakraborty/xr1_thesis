"""Strict packing and a replay cursor for the native loader's uniform sample order."""
import copy
import inspect
from pathlib import Path

import torch

from contract import RECIPE, require, stats
from mibot.data.collate.custom_collate import CustomCollate
from mibot.data.datamodule.doosan_datamodule import shared_memory_budget
from mibot.data.datasets.doosan_json_dataset import DoosanJsonDataset
from mibot.utils.doosan_native_conditioning import check_batch, to_rows
from mibot.utils.doosan_replay import seed_worker, stable_sample_seed

AUGMENTATION_CONTRACT = 'doosan_photometric_prompt_scheduled_draw_v1'


def params(root, *, training):
    values = stats()
    cfg = {key: values[key] for key in ('mean', 'std', 'q01', 'q99')}
    cfg.update(paths=[str(root)], action_contract=RECIPE['action_contract'], action_length=30,
               batch_size=RECIPE['batch'] if training else 1, sampler_seed=RECIPE['seed'],
               use_wrench=False, deterministic_replay=training)
    return dict(train_datasets=cfg, max_steps=RECIPE['steps'] if training else 1)


class NativeTrainingDataset(DoosanJsonDataset):
    def __init__(self, root, population):
        require(RECIPE['augmentation_contract'] == AUGMENTATION_CONTRACT, 'Native augmentation contract differs')
        self.cache_aliases = {}
        for record in population['relocations'].values():
            for camera, path in record['relocated_paths'].items():
                original = record['original_paths'][camera]
                previous = self.cache_aliases.setdefault(path, original)
                require(previous == original, f'Ambiguous cache alias {path}')
        super().__init__(params(root, training=True))

    def _sample_seed(self, sample, index):
        # The dataset index is the ordinal in the immutable scheduled stream,
        # including across reshuffled cycles and independent of worker order.
        if index < 0:
            index += len(self)
        return stable_sample_seed(sample['file'], sample['frame_index'], self._replay_root,
                                  self.sampler_seed, draw_ordinal=index)

    def _images(self, traj, keys, frame):
        if self.cache_aliases:
            traj = dict(traj, videos=copy.deepcopy(traj['videos']))
            for entries in traj['videos'].values():
                for item in entries:
                    item['path'] = self.cache_aliases.get(item['path'], item['path'])
        return super()._images(traj, keys, frame)


class TrainingCollator(CustomCollate):
    def __init__(self):
        super().__init__(strict_samples=True, expected_views=2)

    def __call__(self, items):
        return to_rows(self.packed(items))

    def packed(self, items):
        return check_batch(super().__call__(items), training=True)


def schedule_identity(dataset):
    import hashlib
    from array import array
    import sys

    ids = array('Q', dataset.samples.indices)
    if sys.byteorder != 'little':
        ids.byteswap()
    require(ids.itemsize == 8 and len(ids) == RECIPE['batch'] * RECIPE['steps'],
            'Uniform sample horizon differs')
    return hashlib.sha256(ids).hexdigest()


def loader(dataset, collator, *, offset=0, batch_bytes=0):
    batch = RECIPE['batch']
    workers = RECIPE['workers']
    require(0 <= offset < len(dataset) and offset % batch == 0, 'Invalid native replay cursor')
    require('in_order' in inspect.signature(torch.utils.data.DataLoader).parameters,
            'Production worker replay requires explicit in_order support')
    shared_memory_budget(batch_bytes, workers=workers, prefetch_factor=RECIPE['prefetch'])
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch, sampler=range(offset, len(dataset)), num_workers=workers,
        worker_init_fn=seed_worker, collate_fn=collator, persistent_workers=True,
        prefetch_factor=RECIPE['prefetch'], in_order=True, timeout=600,
        generator=torch.Generator().manual_seed(RECIPE['seed']),
    )


def to_device(batch, device):
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def draw(dataset, index):
    m = dataset.samples[index]
    return [Path(m['file']).relative_to(dataset._replay_root).as_posix(), int(m['frame_index'])]


def verify_row_association(batch, single_batches):
    """Compare a worker B24 with independent B1 packs in schedule order."""
    patch_start = target_start = 0
    for row, single in enumerate(single_batches):
        length, = single['native_row_lengths']
        condition, = single['native_condition_lengths']
        require(batch['native_row_lengths'][row] == length
                and batch['native_condition_lengths'][row] == condition, 'Scheduled row bounds differ')
        for key in ('input_ids', 'position_ids'):
            torch.testing.assert_close(batch[key][..., row:row + 1, :length], single[key], rtol=0, atol=0)
        patch_end = patch_start + len(single['pixel_values'])
        torch.testing.assert_close(batch['pixel_values'][patch_start:patch_end], single['pixel_values'], rtol=0, atol=0)
        torch.testing.assert_close(batch['image_grid_thw'][2 * row:2 * row + 2], single['image_grid_thw'], rtol=0, atol=0)
        for key in ('state', 'action', 'action_mask', 'vlm_action_actual_length'):
            torch.testing.assert_close(batch[key][row:row + 1], single[key], rtol=0, atol=0)
        target_end = target_start + len(single['vlm_action_target'])
        for key in ('vlm_action_target', 'vlm_action_mask'):
            torch.testing.assert_close(batch[key][target_start:target_end], single[key], rtol=0, atol=0)
        patch_start, target_start = patch_end, target_end
    require(patch_start == len(batch['pixel_values']) and target_start == len(batch['vlm_action_target']),
            'Unbound camera patches or auxiliary targets')
