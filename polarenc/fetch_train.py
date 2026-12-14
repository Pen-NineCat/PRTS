"""Fetch the pinned GLUE archive and materialize only SST-2/train.tsv."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from .pilot import PROJECT, SOURCE, SOURCE_SHA256, TRAIN_SHA256
from .runner import atomic_file, single_writer, stop_signals


def ensure(path, payload, expected):
    if sha256(payload).hexdigest() != expected:
        raise ValueError(f'SHA-256 does not match pinned source: {path.name}')
    if path.exists():
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Refuse to overwrite different local data: {path}')
    else:
        atomic_file(path, lambda f: f.write(payload))


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=PROJECT/'data')
    args = parser.parse_args(argv)
    with stop_signals() as stop, single_writer(args.output):
        archive = args.output/'SST-2.zip'
        if archive.exists():
            payload = archive.read_bytes()
        else:
            with urlopen(SOURCE, timeout=20) as response:
                payload = response.read(10 * 1024 * 1024)
        if stop.requested:
            print('Paused before download commit.')
            return
        ensure(archive, payload, SOURCE_SHA256)
        with ZipFile(BytesIO(payload)) as z:
            training = z.read('SST-2/train.tsv')
        output = args.output/'SST-2/train.tsv'
        ensure(output, training, TRAIN_SHA256)
        print(f'{output}  SHA-256={TRAIN_SHA256}')


if __name__ == '__main__':
    main()
