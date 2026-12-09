"""Package complete audited study; no optimizer, model selection, or network IO."""
import hashlib
import json
import zipfile
from pathlib import Path


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    root = Path(__file__).resolve().parent
    output = root.parent / (root.name + '_full.zip')
    assert not output.exists(), 'Do not overwrite an earlier archive'
    required = ('protocol.json','preflight.json','completion.json','audit.json','summary.json',
                'decisions.json','counts.tsv','timing.json','timing_protocol.json',
                'results.png','results.pdf','REPORT_JA.md','theory/theory.md',
                'theory/linear_check.py','theory/linear_check.json')
    assert all((root/p).is_file() for p in required)
    audit=json.loads((root/'audit.json').read_text())
    assert audit['passed'] and audit['completed']==112
    assert json.loads((root/'timing.json').read_text())['complete']
    protocol=json.loads((root/'protocol.json').read_text())
    assert all(sha(root/p)==h for p,h in protocol['sources'].items())
    assert len(list((root/'runs').glob('*.pt')))==112
    assert len(list((root/'snapshots').glob('*.pt')))==32
    files=sorted(p for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts
                 and p.name not in ('SHA256SUMS','archive_receipt.json'))
    assert all(not p.is_symlink() for p in files)
    manifest=root/'SHA256SUMS'
    manifest.write_text(''.join(sha(p)+'  '+p.relative_to(root).as_posix()+'\n' for p in files))
    files.append(manifest)
    with zipfile.ZipFile(output,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:
            z.write(p,p.relative_to(root).as_posix())
    with zipfile.ZipFile(output) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(files)
        for line in z.read('SHA256SUMS').decode().splitlines():
            digest,name=line.split('  ',1)
            assert hashlib.sha256(z.read(name)).hexdigest()==digest
    receipt=dict(path=str(output),sha256=sha(output),size_bytes=output.stat().st_size,
                 members=len(files),manifest_sha256=sha(manifest),
                 main_updates=audit['main_updates'],completed=audit['completed'],
                 full_raw_runs=112,bp_snapshots=32)
    (root.parent/'adaptive_depth_archive_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':
    main()
