"""Snapshot the transcript index and review checkpoints before each run."""
import gzip
import os
import shutil
import sqlite3
import tempfile
import time
from pathlib import Path
from archive import ROOT


def backup(db, directory=ROOT/'backups'):
    directory.mkdir(mode=0o700,parents=True,exist_ok=True)
    now=time.time()
    dest=directory/time.strftime('private-%Y%m%d-%H%M%S.sqlite.gz',time.gmtime(now))
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        path=Path(tmp)/'copy'
        conn=sqlite3.connect(path)
        try:
            db.backup(conn)
            if conn.execute('PRAGMA quick_check').fetchone()!=('ok',):
                raise RuntimeError('invalid SQLite snapshot')
        finally:
            conn.close()
        archive=Path(tmp)/'backup.gz'
        with path.open('rb') as src, gzip.open(archive,'wb') as out:
            shutil.copyfileobj(src,out)
        with gzip.open(archive,'rb') as src, path.open('rb') as orig:
            while chunk:=src.read(65536):
                if orig.read(len(chunk))!=chunk: raise RuntimeError('snapshot mismatch')
            if orig.read(1): raise RuntimeError('short snapshot')
        os.replace(archive,dest)
    for old in directory.glob('private-????????-??????.sqlite.gz'):
        if old.stat().st_mtime < now-30*86400: old.unlink()
