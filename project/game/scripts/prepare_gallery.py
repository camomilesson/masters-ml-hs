"""Export the complete mainland official-test pool for random classroom rounds.

Strip JPEG metadata without recompressing pixels. No filtering by prediction error.
"""
import csv, hashlib, io, json
from pathlib import Path
from PIL import Image
ROOT = Path(__file__).resolve().parents[2]
GAME = ROOT / 'game'


def strip_metadata(data):
    assert data[:2] == b'\xff\xd8'
    output = bytearray(data[:2])
    position = 2
    while position < len(data):
        start = position
        assert data[position] == 255
        while data[position] == 255:
            position += 1
        marker = data[position]
        position += 1
        if marker == 0xDA:  # Preserve the entire compressed scan.
            output.extend(data[start:])
            return bytes(output)
        size = int.from_bytes(data[position:position + 2], 'big')
        end = position + size
        if not (0xE0 <= marker <= 0xEF or marker == 0xFE):
            output.extend(data[start:end])
        position = end
    raise ValueError('JPEG has no scan')


def main():
    with (ROOT / 'results/final_test_v1/test_manifest.csv').open() as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == 1816 and len({row['id'] for row in rows}) == 1816
    photos = []
    for row in rows:
        key = hashlib.sha256(('donde-test-v1:' + row['id']).encode()).hexdigest()[:20]
        original = (ROOT / 'data/images/test' / f"{row['id']}.jpg").read_bytes()
        clean = strip_metadata(original)
        with Image.open(io.BytesIO(original)) as before, Image.open(io.BytesIO(clean)) as after:
            assert before.convert('RGB').tobytes() == after.convert('RGB').tobytes()
            assert not after.getexif()
        path = f'/photos/{key}.jpg'
        (GAME / 'public' / path.lstrip('/')).write_bytes(clean)
        photos.append(dict(key=key, path=path, sourceId=row['id'], region=row['region'],
                           latitude=float(row['latitude']), longitude=float(row['longitude'])))
    assert len({photo['key'] for photo in photos}) == len(photos)
    (GAME / 'gallery.server.json').write_text(json.dumps(photos, indent=2) + '\n')
    # Keep prior assets for games that were already open when this deploy happened.
    print(f'Exported {len(photos)} official-test photos; decoded RGB pixels verified unchanged.')


if __name__ == '__main__':
    main()
