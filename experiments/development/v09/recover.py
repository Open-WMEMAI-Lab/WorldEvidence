"""Recover V9 by content identity, including publisher-independent extracted copies."""
import argparse
import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def recover(roots, out, archives, members):
    out.mkdir(parents=True, exist_ok=True)
    # Each digest can map to multiple names (checkpoint and final are identical).
    targets = {}
    for name, v in archives.items():
        targets.setdefault((v['bytes'], v['sha256']), []).append(out / name)
    for group, entries in members.items():
        for name, v in entries.items():
            targets.setdefault((v['bytes'], v['sha256']), []).append(out / 'members' / group / name)
    sizes = {k[0] for k in targets}
    done, errors, inventory = set(), [], []
    staging = out / '.recovery-part'
    def accept(key, src):
        for dest in targets[key]:
            if dest not in done:
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.resolve() != src.resolve():
                    temp = dest.with_name(dest.name + '.part')
                    shutil.copyfile(src, temp)
                    os.replace(temp, dest)
                done.add(dest)
    def stream(src, size):
        h = hashlib.sha256()
        with staging.open('wb') as dst:
            count = 0
            while block := src.read(4 * 1024**2):
                count += len(block)
                if count > size:
                    raise ValueError('Member longer than declared')
                h.update(block)
                dst.write(block)
        if count == size and (size, h.hexdigest()) in targets:
            accept((size, h.hexdigest()), staging)
        staging.unlink(missing_ok=True)
    def inspect(p):
        size = p.stat().st_size
        if size in sizes:
            key = (size, sha(p))
            if key in targets:
                accept(key, p)
        if not zipfile.is_zipfile(p):
            return
        # Read matching-size members only, independent of names or nesting paths.
        with zipfile.ZipFile(p) as z:
            for info in z.infolist():
                if info.is_dir() or info.file_size not in sizes:
                    continue
                if all(dest in done for key, ds in targets.items() if key[0] == info.file_size for dest in ds):
                    continue
                with z.open(info) as f:
                    stream(f, info.file_size)
    seen = set()
    for root in [out, *roots]:
        print('Input root:', root, 'exists:', root.is_dir(), flush=True)
        for directory, dirs, files in os.walk(root, followlinks=True, onerror=lambda e: errors.append(str(e))):
            key = Path(directory).resolve()
            if key in seen:
                dirs.clear()
                continue
            seen.add(key)
            for name in sorted(files):
                p = Path(directory) / name
                if p == staging or name.endswith('.part'):
                    continue
                try:
                    if len(inventory) < 100:
                        inventory.append({'path': str(p), 'bytes': p.stat().st_size})
                    inspect(p)
                except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as e:
                    errors.append(f'{p}: {e}')
                finally:
                    staging.unlink(missing_ok=True)
    # If archives were recovered from a bundle, inspect the canonical ZIPs too.
    for name in archives:
        p = out / name
        if p in done:
            inspect(p)
    verified = {name: str(out/name) for name in archives if out/name in done}
    groups = {g: str(out/'members'/g) for g, entries in members.items()
              if all(out/'members'/g/n in done for n in entries)}
    receipt = dict(verified_archives=verified, verified_member_groups=groups,
                   missing_archives=sorted(set(archives)-set(verified)),
                   missing_members={g: [n for n in entries if out/'members'/g/n not in done]
                                    for g, entries in members.items()},
                   inventory_first_100=inventory, errors=errors,
                   status='ready' if len(groups)==len(members) else 'incomplete')
    temp = out / 'v9-recovery.tmp'
    temp.write_text(json.dumps(receipt, indent=2))
    os.replace(temp, out/'v9-recovery.json')
    print(json.dumps(receipt, indent=2), flush=True)
    return receipt


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, action='append', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--archives', type=Path, required=True)
    p.add_argument('--members', type=Path, required=True)
    a = p.parse_args()
    recover(a.root, a.out, json.loads(a.archives.read_text()), json.loads(a.members.read_text()))
