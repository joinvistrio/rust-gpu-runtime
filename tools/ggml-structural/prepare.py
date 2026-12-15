#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Verified HTTPS source and pinned CMake wheel, isolated under the approved tmp."""
import hashlib
import io
import json
import pathlib
import subprocess
import tarfile
import urllib.request
import venv

BASE = pathlib.Path('/var/lib/openbot/tmp/opencode/ggml-structural')
REV = '4b326040f9303c302abf1ab9703261be2286b167'
SOURCE_HASH = '551c1f83c226d1ccd13f9be851f509791a98e81ad9b6f24ff262289dbaa7cdbd'
WHEEL = 'cmake-3.31.10-py3-none-manylinux_2_17_aarch64.manylinux2014_aarch64.whl'
BASE.mkdir(exist_ok=True)
data = urllib.request.urlopen('https://codeload.github.com/ggml-org/ggml/tar.gz/' + REV).read()
assert hashlib.sha256(data).hexdigest() == SOURCE_HASH
source = BASE / ('ggml-' + REV)
if not source.exists():
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as archive:
        for member in archive.getmembers():
            if not (member.isfile() or member.isdir()):
                raise RuntimeError('Unexpected archive member type')
            if not (BASE / member.name).resolve().is_relative_to(BASE.resolve()):
                raise RuntimeError('Unsafe archive path')
        archive.extractall(BASE)
else:
    # Do not trust previously extracted executable sources just because the
    # archive was downloaded again: compare every regular file before building.
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as archive:
        expected = set()
        for member in archive.getmembers():
            if member.isfile():
                path = BASE / member.name
                assert not path.is_symlink() and path.read_bytes() == archive.extractfile(member).read(), member.name
                expected.add(path.relative_to(source))
        assert {p.relative_to(source) for p in source.rglob('*') if p.is_file()} == expected
metadata = json.load(urllib.request.urlopen('https://pypi.org/pypi/cmake/3.31.10/json'))
wheel = next(item for item in metadata['urls'] if item['filename'] == WHEEL)
wheel_data = urllib.request.urlopen(wheel['url']).read()
wheel_hash = hashlib.sha256(wheel_data).hexdigest()
assert wheel_hash == wheel['digests']['sha256']
(BASE / WHEEL).write_bytes(wheel_data)
if not (BASE / 'venv').exists():
    venv.EnvBuilder(with_pip=True).create(BASE / 'venv')
subprocess.run([str(BASE / 'venv/bin/pip'), 'install', '--no-index', '--no-deps', str(BASE / WHEEL)], check=True)
(BASE / 'preparation.json').write_text(json.dumps({
    'revision': REV, 'archive_sha256': SOURCE_HASH, 'wheel': WHEEL,
    'wheel_sha256': wheel_hash, 'wheel_url': wheel['url'],
}, indent=2) + '\n')
print((BASE / 'preparation.json').read_text())
