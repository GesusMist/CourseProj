#!/usr/bin/env python3
"""Correct the official Linux wheel's inconsistent internal tag, after decoding.

PyPI distributes decord-0.6.0-py3-none-manylinux2010_x86_64.whl, SHA256
51997f20be8958e23b7c4061ba45d0efcd86bffd5fe81c695d0befee0d442976,
but its WHEEL says cp36-cp36m. Its Python interface uses ctypes, not libpython.
No library/source bytes are changed; a real decode must pass before metadata repair.
"""
import base64
import csv
import hashlib
from importlib import metadata
import io
import json
from pathlib import Path

import decord
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
dist = metadata.distribution("decord")
if dist.version != "0.6.0":
    raise RuntimeError("This repair applies only to decord 0.6.0")
video = ROOT / "third_party/Ctrl-World/dataset_example/droid_subset/videos/val/899/0.mp4"
reader = decord.VideoReader(str(video), ctx=decord.cpu(0), num_threads=1)
frames = reader.get_batch([8, 9, 10, 11, 12]).asnumpy()
if frames.shape != (5, 192, 320, 3) or frames.dtype != np.uint8 or not np.isfinite(frames).all():
    raise RuntimeError("Decord real-video smoke failed")
wheel = Path(dist.locate_file("decord-0.6.0.dist-info/WHEEL"))
old = wheel.read_bytes()
old_tag = b"Tag: cp36-cp36m-manylinux2010_x86_64"
new_tag = b"Tag: py3-none-manylinux2010_x86_64"
if old_tag not in old and new_tag not in old:
    raise RuntimeError("Unexpected Decord wheel metadata; refusing generic retagging")
new = old.replace(old_tag, new_tag)
if new != old:
    wheel.write_bytes(new)
    record = wheel.with_name("RECORD")
    entries = list(csv.reader(io.StringIO(record.read_text())))
    checksum = base64.urlsafe_b64encode(hashlib.sha256(new).digest()).rstrip(b"=").decode()
    for row in entries:
        if row[0] == "decord-0.6.0.dist-info/WHEEL":
            row[1], row[2] = "sha256=" + checksum, str(len(new))
    stream = io.StringIO()
    csv.writer(stream).writerows(entries)
    record.write_text(stream.getvalue())
    evidence = {"repair": "metadata_only_no_code_or_library_changes", "old_wheel": old.decode(),
                "new_wheel": new.decode(), "pypi_url": "https://pypi.org/pypi/decord/0.6.0/json",
                "real_decoded_shape": list(frames.shape), "decoded_sha256": hashlib.sha256(frames.tobytes()).hexdigest(),
                "library_sha256": hashlib.sha256(Path(decord.__file__).parent.joinpath("libdecord.so").read_bytes()).hexdigest()}
    (ROOT / "docs/environment/decord_metadata_repair.json").write_text(json.dumps(evidence, indent=2) + "\n")
print("Decord real-video decode passed; wheel tag matches the published py3-none filename")
