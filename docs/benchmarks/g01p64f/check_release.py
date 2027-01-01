#!/usr/bin/env python3
"""Strictly bind the isolated DA lifecycle to all eight real worker exit statuses."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from check_stop8 import audit as audit_stop8

STAGES=['idle','drained','synced','unregistered','before_drop','python_released']
PATTERN=re.compile(r'AFD_KV_EXIT pid=(\d+) stage=([a-z_]+)\b')


def audit(root):
    root=Path(root).resolve()
    result=audit_stop8(root)
    result['schema']='g01-kv-1'
    result['stop8_ok']=result['ok']
    result['ok']=False
    rows={w['worker']:w for w in result['workers'] if w['role']=='da'}
    failures=result['errors']
    if len(rows)!=2:
        failures.append('DA count is not 2')
    for row in rows.values():
        row['kv_stages']=[]
    if not ((root/'bench.ok').is_file() or
            ((root/'debug.ok').is_file() and (root/'profile.http.ok').is_file())):
        failures.append('incomplete workload marker')
    for filename in ('da.log','pa.log','ffn.log'):
        path=root/filename
        if filename not in result['sha256']:
            failures.append('missing '+filename)
            continue
        data=path.read_bytes()
        if hashlib.sha256(data).hexdigest()!=result['sha256'][filename]:
            failures.append('concurrently changing '+filename)
            continue
        for line,text in enumerate(data.decode('utf-8','replace').split('\n'),1):
            if 'AFD_KV_EXIT' not in text:
                continue
            m=PATTERN.search(text)
            if not m or text.count('AFD_KV_EXIT')!=1 or filename!='da.log':
                failures.append(f'{filename}:{line} malformed or misplaced release record')
                continue
            pid,stage=m.groups()
            row=rows.get(int(pid))
            if row is None:
                failures.append(f'{filename}:{line} unmapped release PID {pid}')
                continue
            row['kv_stages'].append(dict(line=line,stage=stage))
    released=0
    for pid,row in rows.items():
        stages=row['kv_stages']
        if [e['stage'] for e in stages]!=STAGES:
            failures.append(f'DA {pid} missing, duplicate, failed or reordered release')
        elif row.get('release_line') and stages[-1]['line']>=row['release_line']:
            failures.append(f'DA {pid} KV release not earlier than CAM release')
        else:
            released+=1
    result.update(python_release_observed=released,
                  ok=result['stop8_ok'] and not failures and released==2)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    dst=args.output or args.run/'stop8.kv.control.json'
    result=audit(args.run)
    with dst.open('x',encoding='utf-8') as out:
        json.dump(result,out,indent=2)
        out.write('\n')
    print(json.dumps(dict(output=str(dst),ok=result['ok'],stop8_ok=result['stop8_ok'],
                          released=result['python_release_observed'],zero=result.get('exits_zero'),
                          missing=len(result['missing']),errors=len(result['errors']),fatal=len(result['fatal']))))
    return 0 if result['ok'] else 1


if __name__=='__main__':
    os.umask(0o077)
    raise SystemExit(main())
