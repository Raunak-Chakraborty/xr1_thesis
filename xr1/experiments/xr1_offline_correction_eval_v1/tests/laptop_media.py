"""Read-only local video and cached processor byte checks. No archived pixel parity claim."""
import argparse
from pathlib import Path
import sys

import cv2
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from artifacts import contained, read, require, verify
from corpus import CAMERAS, selection
from evaluate import PARITY_ROWS
from workstation import PROCESSOR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("val", "video_val", "processor_snapshot", "selection"):
        parser.add_argument(name, type=Path)
    p = parser.parse_args()
    cv2.setNumThreads(1)
    for name, checksum in PROCESSOR.items():
        # Hugging Face snapshot members can be relative symlinks to its blob store.
        member = p.processor_snapshot / name
        require(member.resolve(strict=True).is_relative_to(p.processor_snapshot.parents[3].resolve()),
                "Processor path escaped local cache")
        verify(member, checksum)
    windows = selection(p.selection)
    shapes = {}
    for i in PARITY_ROWS:
        w = windows[i]
        name = w["episode_relative"]
        doc = read(contained(p.val, name))
        require(tuple(doc["xr1_export"]["camera_order"]) == CAMERAS, "Camera order differs")
        for camera in CAMERAS:
            entry, = doc["videos"][camera]
            path = contained(p.video_val, str(Path(name).parent / "videos" / Path(entry["path"]).name))
            capture = cv2.VideoCapture(str(path))
            try:
                require(capture.isOpened() and capture.set(cv2.CAP_PROP_POS_FRAMES,
                        w["frame_index"] + int(entry.get("start", 0))), f"Cannot seek {camera} row {i}")
                ok, pixel = capture.read()
                require(ok and pixel.ndim == 3 and pixel.shape[-1] == 3, f"Decode failed: {camera} row {i}")
                image = Image.fromarray(cv2.cvtColor(pixel, cv2.COLOR_BGR2RGB))
                shapes.setdefault(camera, set()).add(image.size)
            finally:
                capture.release()
    print("processor_files_sha256_verified", len(PROCESSOR))
    print("real_local_opencv_decodes", len(PARITY_ROWS) * len(CAMERAS),
          "rows", PARITY_ROWS, "camera_dimensions", shapes)
    print("LOCAL_MEDIA_AND_PROCESSOR_BYTES=PASS (workstation Decord and token/pixel parity pending)")


if __name__ == "__main__":
    main()
