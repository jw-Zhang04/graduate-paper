"""FiHi v2: transfer only the missing suffix. Python 3.9+, standard library."""
import argparse
import io
import struct
import time
import urllib.request
import zipfile
import zlib
from pathlib import Path

URL = 'https://zenodo.org/api/records/15347282/files/Processed_data.zip/content'
MEMBER = 'Processed_data/Audio/processed_audio_20k-96k.csv'
SIZE, PACKED, RAW = 4409272113, 2019749191, 6389490628
PREFIX = 1034944512
TAIL = Path('FiHi_v2_20-96.tail')


def read_range(start, length):
    span = f'{start}-{start + length - 1}'
    req = urllib.request.Request(URL, headers={'Range': 'bytes=' + span,
                                              'Accept-Encoding': 'identity'})
    with urllib.request.urlopen(req, timeout=90) as response:
        if response.status != 206 or response.headers.get('Content-Range') != f'bytes {span}/{SIZE}':
            raise ValueError('Server did not confirm requested range. Stopping.')
        data = response.read()
        if len(data) != length:
            raise OSError('Short response. Run fetch again.')
        return data


def fetch():
    # zipfile adjusts member offsets relative to the supplied directory slice.
    base = SIZE - 10000
    with zipfile.ZipFile(io.BytesIO(read_range(base, SIZE - base))) as z:
        member = z.getinfo(MEMBER)
        if (member.compress_type, member.compress_size, member.file_size) != (8, PACKED, RAW):
            raise ValueError('Unexpected FiHi version')
        header = base + member.header_offset
    head = read_range(header, 512)
    n, extra = struct.unpack_from('<HH', head, 26)
    if head[:4] != b'PK\x03\x04' or head[30:30+n].decode() != MEMBER:
        raise ValueError('Unexpected member')
    start = header + 30 + n + extra
    with TAIL.open('ab') as out:
        pos = PREFIX + out.tell()
        if pos > PACKED:
            raise ValueError('Local suffix is too large')
        while pos < PACKED:
            length = min(16 * 1024**2, PACKED - pos)
            data = read_range(start + pos, length)
            out.write(data)
            out.flush()
            pos += length
            print(pos - PREFIX, '/', PACKED - PREFIX, flush=True)
            if pos < PACKED:
                time.sleep(1)
    print('Ready to transfer:', TAIL.resolve())


def merge(cache, suffix):
    source = cache / 'high.deflate'
    ledger = cache / 'high.ranges'
    if suffix.stat().st_size != PACKED - PREFIX or not PREFIX <= source.stat().st_size <= PACKED:
        raise ValueError('Missing bytes or wrong file')
    pos = 0
    for a, length in sorted(tuple(map(int, row.split())) for row in ledger.read_text().splitlines()):
        if a != pos or length < 0:
            raise ValueError('Cache no longer matches the contiguous checkpoint')
        pos += length
    if pos != PREFIX:
        raise ValueError('Cache changed. Do not merge.')
    # Validate the entire reconstructed stream before touching the existing files.
    unpack = zlib.decompressobj(-15)
    total = 0
    for path, length in [(source, PREFIX), (suffix, PACKED - PREFIX)]:
        with path.open('rb') as stream:
            while length:
                chunk = stream.read(min(length, 1024**2))
                if not chunk:
                    raise ValueError('Unexpected EOF')
                total += len(unpack.decompress(chunk))
                length -= len(chunk)
    if not unpack.eof or unpack.unused_data or total != RAW:
        raise ValueError('Incomplete or mismatched compressed stream')
    with source.open('r+b') as dst, suffix.open('rb') as src:
        dst.seek(PREFIX)
        for chunk in iter(lambda: src.read(1024**2), b''):
            dst.write(chunk)
    if source.stat().st_size != PACKED:
        raise OSError('Incomplete write')
    block = 3 * 1024**2
    with ledger.open('a', encoding='ascii') as log:
        for a in range(PREFIX, PACKED, block):
            print(a, min(block, PACKED-a), file=log)
    print('Merged. Run inventory.py high and inventory.py compare before training.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['fetch', 'merge'])
    parser.add_argument('--suffix', type=Path, default=TAIL)
    args = parser.parse_args()
    if args.action == 'fetch':
        fetch()
    else:
        merge(Path(__file__).resolve().parents[6] / 'data' / 'FiHi_v2', args.suffix)
