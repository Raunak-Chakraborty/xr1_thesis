"""Laptop B24 pack and repeated scheduled-draw qualification with real train video frames."""
import argparse
import copy
from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path
import random
import subprocess
from unittest.mock import patch

import torch

from contract import RECIPE, processor_identity, require
from data import NativeTrainingDataset, TrainingCollator, draw, loader, schedule_identity, verify_row_association
from mibot.data.datamodule.doosan_datamodule import shutdown_loader
from mibot.data.datasets.json_dataset import JsonDataset
from mibot.utils.doosan_native_conditioning import row_geometry
from mibot.utils.doosan_replay import stable_sample_seed
from mibot.utils.io import get_value
from qualify import SCHEDULE_SHA


class LocalVideoDataset(NativeTrainingDataset):
    def __init__(self, train_root, videos_root):
        self.videos_root = videos_root
        self.frames = {}
        self.video_indexes = {}
        super().__init__(train_root, {'relocations': {}})

    def _frame_filter(self, video, index):
        if video not in self.video_indexes:
            probe = json.loads(subprocess.check_output(
                ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                 'stream=codec_name,time_base,start_pts,nb_frames:packet=pts', '-of', 'json', str(video)],
                timeout=60))
            stream, = probe['streams']
            timestamps = sorted(int(packet['pts']) for packet in probe['packets'] if 'pts' in packet)
            if (stream['codec_name'] == 'h264' and str(len(timestamps)) == stream.get('nb_frames')
                    and len(timestamps) == len(probe['packets']) == len(set(timestamps))):
                timing = (timestamps, Fraction(stream['time_base']), int(stream['start_pts']))
            else:
                timing = None
            self.video_indexes[video] = timing
        timing = self.video_indexes[video]
        if timing is None:
            return [], f'select=eq(n\\,{index})'
        timestamps, time_base, start = timing
        require(0 <= index < len(timestamps), f'Missing frame index {index} in {video}')
        pts = timestamps[index]
        seek = max(0.0, float((pts - start) * time_base) - .1)
        return ['-ss', str(seek), '-copyts'], f'select=eq(pts\\,{pts})'

    def _images(self, traj, keys, frame):
        from PIL import Image
        import numpy as np

        # Decode by exact stream frame index using the installed ffmpeg.
        # CLAIX separately qualifies its production ZIP cache decoder.
        images = []
        for key in keys:
            for item in get_value(traj, key):
                parts = Path(item['path']).parts
                split = parts.index('splits')
                require(parts[split + 1] == 'train', 'Local probe uses training images only')
                video = self.videos_root.joinpath(*parts[split + 2:])
                index = frame + int(item.get('start', 0))
                frame_key = (video, index)
                if frame_key not in self.frames:
                    seek, selected = self._frame_filter(video, index)
                    completed = subprocess.run(
                        ['ffmpeg', '-nostdin', '-v', 'error', '-threads', '1', *seek, '-i', str(video),
                         '-filter_threads', '1', '-vf', selected, '-frames:v', '1',
                         '-threads', '1', '-c:v', 'png', '-f', 'image2pipe', 'pipe:1'],
                        check=True, stdout=subprocess.PIPE, timeout=60)
                    require(bool(completed.stdout), f'Missing decoded frame {index} in {video}')
                    with Image.open(io.BytesIO(completed.stdout)) as image:
                        self.frames[frame_key] = np.asarray(image.convert('RGB'))
                rgb = self.frames[frame_key]
                images.extend(Image.fromarray(im) for im in JsonDataset._crop_bbox(rgb[None], item.get('crop_bbox')))
        return images


def batch_fingerprint(batch):
    return {key: (list(value.shape), str(value.dtype), hashlib.sha256(value.contiguous().numpy().tobytes()).hexdigest())
            if isinstance(value, torch.Tensor) else value for key, value in batch.items()}


class DigestCollator(TrainingCollator):
    def __call__(self, items):
        return batch_fingerprint(super().__call__(items))


def first_batch_digest(dataset, collator):
    first_draws = torch.utils.data.Subset(dataset, range(RECIPE['batch']))
    stream = loader(first_draws, collator)
    iterator = iter(stream)
    try:
        return next(iterator)
    finally:
        shutdown_loader(stream, iterator)


def fingerprint(sample):
    content = sample['messages'][0]['content']
    return (tuple(item['text'] for item in content if item['type'] == 'text'),
            tuple(hashlib.sha256(item['image'].tobytes()).hexdigest() for item in content if item['type'] == 'image'))


class DrawFingerprints(torch.utils.data.Dataset):
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        draw_index = self.indices[index]
        text, pixels = fingerprint(self.dataset[draw_index])
        return draw_index, hashlib.sha256(repr((text, pixels)).encode()).hexdigest()


def worker_fingerprints(dataset, indices, workers, prefetch):
    stream = torch.utils.data.DataLoader(DrawFingerprints(dataset, indices), batch_size=2, num_workers=workers,
                                         prefetch_factor=prefetch, in_order=True, timeout=120, collate_fn=list)
    return {i: value for pairs in stream for i, value in pairs}


def prompt_fixture(dataset, draw_groups):
    """Exercise the real prompt choice when staged observations offer one prompt."""
    read = dataset._read_json
    for visits in draw_groups:
        identity = dataset.samples[visits[0]]
        trajectory = read(identity['file'])
        original = trajectory['instruction']['general'][0]
        alternate = copy.deepcopy(original)
        alternate['conversations'][0]['value'] += ' Observe the near edge.'
        altered = trajectory | {'instruction': trajectory['instruction'] | {'general': [original, alternate]}}
        with patch.object(dataset, '_read_json', return_value=altered):
            choices = {fingerprint(dataset[i])[0] for i in visits}
        if len(choices) > 1:
            return visits
    raise RuntimeError('Scheduled draw seeds did not exercise the two-prompt fixture')


def local_probe(train_root, videos_root):
    processor_identity()
    collator = TrainingCollator()
    digest_collator = DigestCollator()
    ds = LocalVideoDataset(train_root, videos_root)
    require(schedule_identity(ds) == SCHEDULE_SHA, 'Current scheduled sample sequence differs from dense reference')
    # Decode just the scheduled first B24 frames once, then replay immutable
    # source pixels through the real sample augmentation in each launch.
    serial = [ds[i] for i in range(RECIPE['batch'])]
    print('ACTUAL_SOURCE_CAMERA_DECODE PASS', len(ds.frames), flush=True)
    batch = collator(serial)
    expected_batch_digest = batch_fingerprint(batch)
    verify_row_association(batch, (collator([sample]) for sample in serial))
    del serial
    require(first_batch_digest(ds, digest_collator) == expected_batch_digest,
            'Four-worker B24 values differ from serial')
    # Rebuild the schedule in another dataset and re-request the same draws
    # with a different supported worker count and prefetch depth.
    again = LocalVideoDataset(train_root, videos_root)
    again.frames = ds.frames
    require(schedule_identity(again) == SCHEDULE_SHA, 'Repeated schedule differs')
    with patch.dict(RECIPE, workers=1, prefetch=1):
        require(first_batch_digest(again, digest_collator) == expected_batch_digest,
                'One-worker B24 values differ from serial')
    print('ACTUAL_VIDEO_TRAIN_B24_ROWS PASS', json.dumps(dict(
        **row_geometry(batch), cameras=len(batch['image_grid_thw']), draws=[draw(ds, i) for i in range(24)],
        horizon_lengths=batch['vlm_action_actual_length'].tolist(), schedule_sha256=SCHEDULE_SHA,
        pixel_dtype=str(batch['pixel_values'].dtype), source='local training source videos, production processor',
        row_camera_target_association_exact=True, four_workers_prefetch_two_vs_one_worker_prefetch_one=True)),
        flush=True)

    positions = {x: [] for x in ds.samples.indices[:24]}
    for i, frame in enumerate(ds.samples.indices):
        if frame in positions:
            positions[frame].append(i)
    rng = random.getstate()
    witnesses = {}
    prompt_counts = []
    for repeats in positions.values():
        reference = ds[repeats[0]]
        text, pixels = fingerprint(reference)
        ident = ds.samples[repeats[0]]
        prompt_counts.append(len(ds._read_json(ident['file'])['instruction']['general']))
        seeds = [ds._sample_seed(ds.samples[i], i) for i in repeats]
        require(len(set(seeds)) == len(repeats), 'Same immutable sample reused an augmentation seed')
        alternative_root = Path('/tmp/remounted-native-root')
        relative = Path(ident['file']).relative_to(train_root)
        require(stable_sample_seed(str(alternative_root / relative), ident['frame_index'], str(alternative_root),
                                   RECIPE['seed'], draw_ordinal=repeats[0]) == seeds[0],
                'Relocation changed draw seed')
        require(fingerprint(again[repeats[0]]) == (text, pixels), 'Relaunch changed draw augmentation')
        for i in reversed(repeats[1:]):
            item = ds[i]
            require(ds.samples[i] == ident, 'Repeated ordinal refers to a different frame')
            for key in ('action', 'state', 'action_mask', 'vlm_action_target', 'vlm_action_mask'):
                torch.testing.assert_close(item[key], reference[key], rtol=0, atol=0)
            changed_text, changed_pixels = fingerprint(item)
            if changed_text != text:
                witnesses.setdefault('prompt', [repeats[0], i])
            if changed_pixels != pixels:
                witnesses.setdefault('photometric', [repeats[0], i])
    require('photometric' in witnesses and rng == random.getstate(), 'Image variation or isolated Python RNG failed')
    print('ACTUAL_PROMPT_COUNTS', prompt_counts, 'actual_variation', witnesses.get('prompt'), flush=True)
    if 'prompt' not in witnesses:
        visits = prompt_fixture(ds, positions.values())
        require(rng == random.getstate(), 'Two-choice prompt fixture leaked Python RNG state')
        print('TWO_CHOICE_PROMPT_FIXTURE PASS', visits, flush=True)
    indices = sorted(set(range(8)) | {i for example in witnesses.values() for i in example})
    require(worker_fingerprints(ds, indices, workers=4, prefetch=2)
            == worker_fingerprints(again, list(reversed(indices)), workers=1, prefetch=1),
            'Worker assignment or request order changed draw augmentation')
    print('ACTUAL_SCHEDULED_DRAW_AUGMENTATION PASS', witnesses, 'worker_order_exact', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('train_root', type=Path)
    p.add_argument('train_videos', type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    local_probe(args.train_root.resolve(), args.train_videos.resolve())
