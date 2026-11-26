"""Build clean GitHub sources, offline scientific artifacts and Overleaf ZIPs.

Uses an explicit file selection. Never reads .env or Git credential stores.
Original working files, Git history and frozen results remain in place.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import zipfile

from verify_release import verify

ROOT = Path(__file__).resolve().parents[1]
EDITORIAL = {
    'final_manuscript_revision.py', 'finalize_supplementary.py',
    'insert_station_profile_table.py', 'integrate_calibration_robustness.py',
    'integrate_environmental_capabilities.py', 'integrate_forecast_trust.py',
    'integrate_interval_calibration.py', 'refine_manuscript_closure.py',
    'package_review_20261016.py',
}
ALLOWED = {'.py','.ps1','.toml','.yaml','.yml','.json','.jsonl','.sha256','.txt',
           '.md','.csv','.parquet','.geojson','.bib','.tex','.pdf','.png','.zip','.cff'}


def scan(name, data):
    if Path(name).suffix in {'.parquet','.png','.pdf','.zip'}:
        return
    text = data.decode('utf-8', errors='replace')
    patterns = [r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----',
                r'\bgh[pousr]_[A-Za-z0-9]{30,}\b',
                r'\bgithub_pat_[A-Za-z0-9_]{30,}\b',
                r'(?i)["\x27](?:authorization|access_token|api_key|refresh_token)["\x27]\s*:\s*["\x27](?:Bearer\s+)?[A-Za-z0-9_./+=-]{24,}["\x27]']
    if any(re.search(p,text) for p in patterns):
        raise ValueError('Potential credential material in selected file: '+name)


def add(items, path, name=None):
    name = name or path.relative_to(ROOT).as_posix()
    if path.is_symlink():
        raise ValueError('Symlink in release selection: '+name)
    data=path.read_bytes()
    scan(name,data)
    items[name]=data


def collect(items, folder, suffixes=ALLOWED):
    for path in sorted((ROOT/folder).rglob('*')):
        if path.is_file() and path.suffix in suffixes and not any(
            part in {'__pycache__','.git','.pytest_cache'} for part in path.parts):
            add(items,path)


def write_archive(path, items):
    hashes={name:hashlib.sha256(data).hexdigest() for name,data in sorted(items.items())}
    entries=dict(items)
    entries['CHECKSUMS.sha256']=''.join(f'{digest}  {name}\n' for name,digest in hashes.items()).encode()
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,data in sorted(entries.items()):
            info=zipfile.ZipInfo(name,date_time=(2026,1,1,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            info.external_attr=0o100644 << 16
            z.writestr(info,data)
    verify(path)
    return {'file':path.name,'files':len(entries),'bytes':path.stat().st_size,
            'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out=args.output or ROOT/'release'/('v1.0.0-'+stamp)
    out.mkdir(parents=True,exist_ok=False)
    source={}
    for name in ['README.md','REPRODUCIBILITY.md','LICENSE','THIRD_PARTY_NOTICES.md',
                 'CITATION.cff','.zenodo.json','.gitignore','.env.example',
                 'pyproject.toml','MANIFEST.in','requirements-baselines.in','requirements-baselines.lock',
                 'requirements-release.lock']:
        add(source,ROOT/name)
    for folder in ['src/co2_tsfm','tests','configs','docs','.github']:
        collect(source,folder)
    for p in sorted((ROOT/'scripts').iterdir()):
        if p.is_file() and p.suffix in {'.py','.ps1'} and p.name not in EDITORIAL:
            add(source,p)
    # Sources and small metadata only; observations/results are in a separate archive.
    export=out/'github-source'
    for name,data in source.items():
        p=export/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
    records=[write_archive(out/'co2-tsfm-source-v1.0.0.zip',source)]
    artifacts={}
    for folder in ['data/derived','data/reference_cartography','data/external_validation_2025',
                   'results/metrics','results/statistics','results/manifests','results/tables',
                   'results/figure_data','results/context_ablation','results/prophet_tsfm_hybrids',
                   'results/environmental_capabilities','results/forecast_trust',
                   'results/interval_calibration','results/calibration_robustness',
                   'results/external_validation','results/revision_20261016','results/predictions',
                   'manuscript/supplementary_data']:
        collect(artifacts,folder)
    # The pinned external repository's program/config files are not ours to relicense.
    # Its original ICOS observation files carry their own CC BY attribution in headers.
    raw_snapshot=ROOT/'data/reference_catret_ruber/snapshot/data'
    if raw_snapshot.is_dir():
        import csv
        import io
        for path in sorted(raw_snapshot.glob('*.CO2')):
            add(artifacts,path,'data/icos_original/'+path.name)
        manifest_src=ROOT/'data/derived/source_manifest.csv'
        if manifest_src.is_file():
            rows=list(csv.DictReader(manifest_src.read_text(encoding='utf-8').splitlines()))
            co2_rows=[r for r in rows if r['source_path'].lower().endswith('.co2')]
            buf=io.StringIO()
            fieldnames=['archive_path']+list(rows[0].keys())
            writer=csv.DictWriter(buf,fieldnames=fieldnames,lineterminator='\n')
            writer.writeheader()
            for r in co2_rows:
                fname=Path(r['local_path']).name
                writer.writerow({'archive_path':'data/icos_original/'+fname,**r})
            manifest_bytes=buf.getvalue().encode('utf-8')
            scan('data/icos_original/MANIFEST.csv',manifest_bytes)
            artifacts['data/icos_original/MANIFEST.csv']=manifest_bytes
    add(artifacts,ROOT/'data/reference_catret_ruber/UPSTREAM_SOURCE.json')
    for name in ['manuscript_value_registry.csv','manuscript_value_registry.parquet',
                 'final_checksums.sha256']:
        add(artifacts,ROOT/'results'/name)
    # Do not redistribute provider response bodies, logs, or service metadata.
    # Canonical numeric predictions and evaluation products are archived above.
    for name in ['data_provenance_and_citation.md','pretraining_overlap_audit.md',
                 'calibration_robustness_and_external_validation.md','interval_calibration.md',
                 'forecast_trust.md','environmental_capabilities.md','legacy_reconstruction.md']:
        add(artifacts,ROOT/'reports'/name)
    main=(ROOT/'manuscript/manuscript_ems.tex').read_text(encoding='utf-8')
    supp=(ROOT/'manuscript/supplementary_ems.tex').read_text(encoding='utf-8')
    figures=set(re.findall(r'\\manuscriptfigure\{([^}]+\.png)\}',main))
    figures.update(Path(p).name for p in re.findall(r'\\includegraphics\[[^]]*\]\{([^}]+)\}',supp))
    for name in figures:
        add(artifacts,ROOT/'results/figures'/name)
    for name in ['README.md','REPRODUCIBILITY.md','LICENSE','THIRD_PARTY_NOTICES.md']:
        add(artifacts,ROOT/name)
    records.append(write_archive(out/'co2-tsfm-artifacts-v1.0.0.zip',artifacts))
    # Portable Overleaf layout, including current compiled documents.
    latex={}
    for name in ['manuscript_ems.tex','manuscript_ems.pdf','manuscript_ems.bbl',
                 'supplementary_ems.tex','supplementary_ems.pdf','references.bib']:
        data=(ROOT/'manuscript'/name).read_bytes()
        if name=='supplementary_ems.tex':
            data=data.decode('utf-8').replace('../results/figures/','results/figures/').encode('utf-8')
        latex[name]=data
    for name in figures:
        add(latex,ROOT/'results/figures'/name)
    for p in sorted((ROOT/'manuscript/supplementary_data/submission_files').glob('*.csv')):
        add(latex,p,'supplementary_data/'+p.name)
    latex['README_LaTeX.txt']=(
        'Sube este ZIP a Overleaf con New Project > Upload Project.\n'
        'Elige manuscript_ems.tex como Main File para ver el articulo.\n'
        'Para el suplementario, elige supplementary_ems.tex.\n'
        'Usa pdfLaTeX. Las figuras, tablas y bibliografia ya estan incluidas.\n').encode('utf-8')
    records.append(write_archive(out/'co2-tsfm-overleaf-v1.0.0.zip',latex))
    (out/'release_manifest.json').write_text(json.dumps({'version':'1.0.0',
        'created_utc':datetime.now(timezone.utc).isoformat(),'archives':records},indent=2)+'\n')
    print(json.dumps({'output':str(out),'archives':records},indent=2))


if __name__=='__main__':
    main()
