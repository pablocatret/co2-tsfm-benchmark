"""Check release corruption, traversal prevention and source-audit behaviour."""
import hashlib
from pathlib import Path
import sys
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from verify_release import verify
from co2_tsfm.cli import audit


def test_release_detects_corruption(tmp_path):
    archive = tmp_path / 'bad.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('data.txt', 'changed')
        z.writestr('CHECKSUMS.sha256', hashlib.sha256(b'original').hexdigest()+'  data.txt\n')
    with pytest.raises(ValueError, match='SHA-256 mismatch'):
        verify(archive)


def test_release_rejects_path_traversal(tmp_path):
    archive = tmp_path / 'unsafe.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('../escape.txt', 'data')
    with pytest.raises(ValueError, match='Unsafe ZIP path'):
        verify(archive)


def test_manifest_audit_uses_real_paths_and_detects_change(tmp_path):
    folder=tmp_path/'data/derived'; folder.mkdir(parents=True)
    source=tmp_path/'source.CO2'; source.write_bytes(b'observations')
    (folder/'source_manifest.csv').write_text('local_path,local_sha256\nsource.CO2,'+
        hashlib.sha256(source.read_bytes()).hexdigest()+'\n',encoding='utf-8')
    assert audit(tmp_path)==0
    source.write_bytes(b'changed')
    assert audit(tmp_path)==2


def test_archived_hourly_support_rejects_modified_intermediate(tmp_path, monkeypatch):
    import pandas as pd
    import analyze_forecast_trust as module
    folder=tmp_path/'results/forecast_trust'; folder.mkdir(parents=True)
    path=folder/'daily_hourly_support.parquet'
    pd.DataFrame({'n_valid_hours':[24]}).to_parquet(path)
    (tmp_path/'results/final_checksums.sha256').write_text(
        hashlib.sha256(path.read_bytes()).hexdigest()+
        '  results/forecast_trust/daily_hourly_support.parquet\n')
    monkeypatch.setattr(module,'ROOT',tmp_path)
    assert module.load_archived_hourly_support().n_valid_hours.tolist()==[24]
    path.write_bytes(b'changed')
    with pytest.raises(ValueError,match='SHA-256 mismatch'):
        module.load_archived_hourly_support()


def test_extracted_icos_original_manifest_if_present():
    import csv
    root = Path(__file__).resolve().parents[1]
    manifest = root / 'data/icos_original/MANIFEST.csv'
    if not manifest.is_file():
        pytest.skip('data/icos_original/MANIFEST.csv is only present in extracted artifact archives')
    rows = list(csv.DictReader(manifest.read_text(encoding='utf-8').splitlines()))
    assert len(rows) == 140
    assert len({r['archive_path'] for r in rows}) == 140
    assert audit(root) == 0
