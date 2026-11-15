"""Atomic records, exclusive queue ownership and validated stage commits."""
import fcntl
import hashlib
import json
import os
import shutil
from datetime import datetime
from pathlib import Path

def now(): return datetime.now().astimezone().isoformat()
def read(p): return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''): h.update(block)
    return h.hexdigest()
def atomic(p,data):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+'.partial')
    with t.open('w') as f:
        json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    t.replace(p)
def lock(p):
    f=Path(p).open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);return f
def verify_policy(base):
    policy=read(base/'policy.json')
    for p,h in policy['hashes'].items():
        if sha(Path(p))!=h: raise RuntimeError('Frozen policy input changed: '+p)
    return sha(base/'policy.json')
def valid_stage(dest,fingerprint):
    try:
        r=read(dest/'complete.json')
        return r['fingerprint']==fingerprint and bool(r['files']) and all((dest/n).is_file() and (dest/n).stat().st_size==v['bytes'] and sha(dest/n)==v['sha256'] for n,v in r['files'].items())
    except (OSError,ValueError,KeyError): return False
def stage(root,name,fingerprint,action,validate):
    """Only committed directories with matching content hashes may be reused.

    An interrupted .work directory never constitutes a completed stage.
    Caller validates image readability/geometry both on new and resumed data.
    """
    dest=root/name
    if valid_stage(dest,fingerprint):
        validate(dest);return dest,True
    if dest.exists():
        # Preserve corrupted/old evidence rather than overwrite it.
        dest.rename(root/(name+'.invalid.'+str(__import__('time').time_ns())))
    tmp=root/(name+'.work')
    if tmp.exists():shutil.rmtree(tmp)  # only this case's owned uncommitted stage
    tmp.mkdir(parents=True)
    action(tmp);validate(tmp)
    files={str(p.relative_to(tmp)):{'bytes':p.stat().st_size,'sha256':sha(p)} for p in tmp.rglob('*') if p.is_file()}
    if not files:raise RuntimeError('Empty stage: '+name)
    atomic(tmp/'complete.json',{'fingerprint':fingerprint,'files':files,'committed_at':now()})
    tmp.rename(dest)
    return dest,False
