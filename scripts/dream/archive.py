"""Private, local transcript index. No tool output, thoughts or attachments."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import time

HOME = Path.home()
ROOT = HOME/'.local/state/synap-dream'
BLOCK = re.compile(r'(?i)password|passwd|парол|секрет|токен|token|secret|cookie|bearer|private key|authorization|api.?key|sk-[\w-]+|https?://\S+[@?]|[A-Za-z0-9_+/=-]{36,}|(?:\d[ -]?){12,}|[\w.+-]+@[\w.-]+\.\w+')
SOURCES = {
    'codex': '.codex/sessions/**/*.jsonl',
    'claude': '.claude/projects/*/*.jsonl',
    'agy': '.gemini/antigravity-cli/brain/*/.system_generated/logs/chunks/transcript_full/*.jsonl',
}


def connect():
    os.umask(0o077)
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    db = sqlite3.connect(ROOT/'private.sqlite')
    db.executescript("""
    CREATE VIRTUAL TABLE IF NOT EXISTS turns USING fts5(session UNINDEXED,role UNINDEXED,body);
    CREATE TABLE IF NOT EXISTS files(path PRIMARY KEY,stamp,session);
    CREATE TABLE IF NOT EXISTS dates(id INTEGER PRIMARY KEY,ts INTEGER);
    CREATE TABLE IF NOT EXISTS state(key PRIMARY KEY,val);
    """)
    return db


def extract(agent, d):
    if agent == 'agy':
        if d.get('type')=='USER_INPUT':
            match=re.search(r'<USER_REQUEST>(.*?)</USER_REQUEST>',d.get('content') or '',re.S)
            return 'user',match[1] if match else None
        return {'USER_INPUT':'user','PLANNER_RESPONSE':'assistant'}.get(d.get('type')),d.get('content')
    if agent == 'codex':
        if d.get('type') != 'response_item': return None,None
        m = d.get('payload',{})
        if m.get('type') != 'message' or m.get('phase') == 'commentary': return None,None
    else:
        if d.get('isSidechain') or d.get('isMeta'): return None,None
        m = d.get('message') or {}
    c = m.get('content')
    if isinstance(c,list):
        c = '\n'.join(x['text'] for x in c if x.get('type') in ('text','input_text','output_text'))
    return m.get('role'),c


def ingest(db, cutoff=None):
    now = time.time()-900 if cutoff is None else cutoff
    count = 0
    for agent,glob in SOURCES.items():
        for path in sorted(HOME.glob(glob)):
            if path.is_symlink() or not path.resolve().is_relative_to(HOME): continue
            stat = path.stat()
            if stat.st_mtime > now: continue
            key = str(path.relative_to(HOME))
            if db.execute('SELECT 1 FROM files WHERE path=? AND stamp=?',(key,stat.st_mtime_ns)).fetchone(): continue
            session = agent+'-'+hashlib.sha256(key.encode()).hexdigest()[:20]
            with db, path.open(errors='replace') as f:
                existing = iter(db.execute('SELECT role,body FROM turns WHERE session=? ORDER BY rowid',(session,)).fetchall())
                # Keep source references stable when a session resumes.
                append = False
                for line in f:
                    try:
                        message=json.loads(line)
                        role,body = extract(agent,message)
                    except (ValueError,TypeError,AttributeError,KeyError): continue
                    if role not in ('user','assistant') or not isinstance(body,str): continue
                    body = body.strip()
                    if not body or len(body)>12000 or body.startswith(('<','# AGENTS.md','[Request interrupted')) or BLOCK.search(body): continue
                    if not append and next(existing,None)==(role,body): continue
                    append = True
                    row=db.execute('INSERT INTO turns VALUES (?,?,?)',(session,role,body)).lastrowid
                    stamp=message.get('timestamp') or message.get('created_at')
                    try: ts=int(datetime.fromisoformat(stamp).timestamp()*1000)
                    except (TypeError,ValueError,OverflowError): continue
                    db.execute('INSERT OR REPLACE INTO dates VALUES (?,?)',(row,ts))
                db.execute('INSERT OR REPLACE INTO files VALUES (?,?,?)',(key,stat.st_mtime_ns,session))
                count += 1
    print('Updated files:',count,'indexed turns:',db.execute('SELECT count(*) FROM turns').fetchone()[0])


if __name__ == '__main__':
    db = connect()
    if len(sys.argv)==1: ingest(db)
    elif sys.argv[1]=='show':
        for row in db.execute('SELECT role,body FROM turns WHERE session=? ORDER BY rowid',(sys.argv[2],)): print(*row)
    else:
        query = ' OR '.join('"'+w+'"' for w in re.findall(r'\w+',' '.join(sys.argv[1:])))
        if query:
            for row in db.execute("SELECT session,snippet(turns,2,'[',']','…',24) FROM turns WHERE turns MATCH ? ORDER BY rank LIMIT 10",(query,)): print(*row)
