#!/usr/bin/env python3
"""Validate Decord on an external example, then fix its known Linux wheel tag."""
import argparse
import base64
import csv
import hashlib
from importlib import metadata
import io
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    args = parser.parse_args()
    import decord
    import numpy as np
    dist = metadata.distribution('decord')
    if dist.version != '0.6.0':
        raise ValueError('This narrowly scoped repair applies to decord 0.6.0 only')
    frames = decord.VideoReader(str(args.video), ctx=decord.cpu(0), num_threads=1).get_batch([8, 9, 10, 11, 12]).asnumpy()
    if frames.shape != (5, 192, 320, 3) or frames.dtype != np.uint8:
        raise ValueError('Expected the pinned 899 example video at native resolution')
    wheel = Path(dist.locate_file('decord-0.6.0.dist-info/WHEEL'))
    original = wheel.read_bytes()
    old_tag = b'Tag: cp36-cp36m-manylinux2010_x86_64'
    new_tag = b'Tag: py3-none-manylinux2010_x86_64'
    if old_tag not in original and new_tag not in original:
        raise ValueError('Unrecognized wheel tag; no metadata changed')
    updated = original.replace(old_tag, new_tag)
    if updated != original:
        record = wheel.with_name('RECORD')
        rows = list(csv.reader(io.StringIO(record.read_text())))
        entries = [row for row in rows if row[0] == 'decord-0.6.0.dist-info/WHEEL']
        if len(entries) != 1:
            raise ValueError('Expected one WHEEL entry in RECORD; nothing changed')
        checksum = base64.urlsafe_b64encode(hashlib.sha256(updated).digest()).rstrip(b'=').decode()
        entries[0][1:] = ['sha256=' + checksum, str(len(updated))]
        output = io.StringIO()
        csv.writer(output).writerows(rows)
        wheel.write_bytes(updated)
        record.write_text(output.getvalue())
    print('Real video decode passed; Decord wheel metadata matches the published py3 wheel. No library or source code changed.')


if __name__ == '__main__':
    main()
