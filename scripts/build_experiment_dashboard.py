"""Build a static dashboard with a complete tracked-file evidence inventory.

No experiments are executed. Data are copied verbatim, deduplicated by Git blob
hash, and loaded on demand by the browser. Structured ZIP members are included.
"""
import argparse
import csv
import hashlib
import io
import json
import shutil
import subprocess
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STRUCTURED = {'.csv', '.tsv', '.json', '.jsonl', '.ndjson'}
EXCLUDED = ('results/dashboard/', 'design_mockups/', '.github/')


def blob_sha(data):
    return hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()


def category(path):
    suffix = Path(path).suffix.lower()
    low = path.lower()
    if suffix in STRUCTURED:
        if any(x in low for x in ('manifest', 'environment/', 'selection', 'frozen',
                                  'config', 'budget', 'reservation', 'checkpoint',
                                  'factory', 'inputs/', 'weights', 'runtime')):
            return 'Configuration / provenance'
        return 'Data / measurements'
    if suffix == '.zip':
        return 'Raw archive'
    if suffix in {'.png', '.svg', '.jpg', '.jpeg'}:
        return 'Figure'
    if suffix in {'.md', '.pdf', '.docx', '.pptx', '.tex', '.html'}:
        return 'Report / documentation'
    if suffix in {'.log', '.txt'}:
        return 'Log / text'
    return 'Source / other'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if out == ROOT or ROOT in out.parents and 'results/dashboard' in str(out.relative_to(ROOT)):
        raise ValueError('Output must be separate from dashboard source.')
    out.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOT / 'results/dashboard', out, dirs_exist_ok=True)
    files_dir = out / 'data/files'
    files_dir.mkdir(parents=True, exist_ok=True)
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
    entries = []
    errors = []
    copied = set()

    def record(path, data, archive=None, member=None):
        suffix = Path(member or path).suffix.lower()
        sha = blob_sha(data)
        entry = dict(path=path, study=path.split('/')[0] if '/' in path else 'Repository root',
                     kind=category(member or path), extension=suffix, bytes=len(data), sha=sha,
                     source=(f'https://github.com/SrikarKovvuri/moe-kernel-inference/'
                             f'blob/{revision}/{path}'))
        if archive:
            entry.update(archive=archive, member=member, kind='Archive data / measurements')
        if suffix in STRUCTURED:
            try:
                content = data.decode('utf-8-sig')
                if suffix in {'.csv', '.tsv'}:
                    delimiter = '\t' if suffix == '.tsv' else ','
                    rows = csv.reader(io.StringIO(content), delimiter=delimiter)
                    columns = next(rows, [])
                    count = sum(1 for r in rows if r)
                    entry.update(rows=count, columns=columns)
                elif suffix in {'.jsonl', '.ndjson'}:
                    count = 0
                    for line in content.splitlines():
                        if line.strip():
                            json.loads(line)
                            count += 1
                    entry['rows'] = count
                else:
                    obj = json.loads(content)
                    entry['rows'] = len(obj) if isinstance(obj, (list, dict)) else 1
                destination = f'{sha}{suffix}'
                if destination not in copied:
                    (files_dir / destination).write_bytes(data)
                    copied.add(destination)
                entry['local'] = 'data/files/' + destination
            except (UnicodeError, ValueError, csv.Error) as exc:
                entry['preview_error'] = str(exc)
                errors.append(dict(path=path, member=member, error=str(exc)))
        entries.append(entry)

    for path in sorted(filter(None, tracked)):
        if path.startswith(EXCLUDED):
            continue
        p = ROOT / path
        if not p.is_file() or p.is_symlink():
            continue
        data = p.read_bytes()
        record(path, data)
        if p.suffix.lower() == '.zip':
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                for member in z.infolist():
                    if not member.is_dir() and Path(member.filename).suffix.lower() in STRUCTURED:
                        record(path, z.read(member), archive=path, member=member.filename)

    direct = [e for e in entries if e.get('local') and not e.get('archive')]
    members = [e for e in entries if e.get('archive')]
    stats = dict(tracked_files=len(entries)-len(members),
                 structured_files=len(direct), archive_members=len(members),
                 studies=len({e['study'] for e in direct}),
                 archives=sum(e['extension'] == '.zip' for e in entries),
                 unique_data_files=len(copied),
                 bytes=sum(p.stat().st_size for p in files_dir.iterdir()),
                 by_study=dict(sorted(Counter(e['study'] for e in direct).items())))
    inventory = dict(revision=revision, stats=stats, entries=entries, errors=errors,
                     exclusions=['Dashboard-generated files', 'Nonfunctional design_mockups',
                                 'GitHub workflow definitions', 'Untracked/private files'],
                     coverage='All tracked files outside the listed exclusions are indexed. '
                              'All UTF-8 CSV, TSV, JSON and JSONL files and structured ZIP members '
                              'are previewed; other artifacts link to their immutable '
                              'repository source. '
                              'File counts include configurations and provenance, not just runs.')
    (out / 'data/inventory.json').write_text(json.dumps(inventory, separators=(',', ':')) + '\n')
    if errors:
        raise ValueError(f'{len(errors)} structured files failed validation: {errors[:5]}')
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
