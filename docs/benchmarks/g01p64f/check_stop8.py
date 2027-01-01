#!/usr/bin/env python3
"""Check a completed 129 2PA+2DA+4F run, without probing or controlling processes."""
import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

# Physical NPU index -> service, role rank in the joint eight-rank CAM group.
MAP = [('pa',0),('da',2),('pa',1),('da',3)] + [('ffn',i) for i in range(4,8)]
FATAL = re.compile(
    r'malloc\(\):|free\(\):|realloc\(\):|munmap_chunk|double free|invalid pointer|'
    r'corrupt(?:ed|ion)\b|SIG(?:SEGV|ABRT|ILL|BUS|FPE|KILL)\b|'
    r'segmentation fault|fatal python error|traceback \(most recent call last\)|'
    r'workers still running after|core dumped|terminate called after throwing|'
    r'\bAFD_STOP8 error=|\bAFD_TEARDOWN\b.*(?:core\.(?:unknown|unavailable)| error=)|'
    r'\bERROR\s+\d\d-\d\d\s+\d\d:\d\d:|\bAFD_KV_EXIT\b.*\bfail(?:ed)?\b',
    re.I)
ACTION = re.compile(r'\(Worker[^\)]*?pid=(\d+)\).*?CAM V2 (Flash receiver drained|PD role owners released) rank=(\d+)\b')
WAIT = re.compile(r'\(EngineCore[^\)]*?pid=(\d+)\).*?Executor: waiting for worker exit count=(\d+)')
STATUS = re.compile(r'AFD_STOP8 parent=(\d+) child=(\d+) exitcode=(-?\d+|None)\b')
PRIOR = re.compile(r'AFD_TEARDOWN pid=(\d+) ns=\d+ core\.child child=(\d+) exitcode=(-?\d+|None)\b')


def unique_keys(pairs):
    obj = {}
    for k,v in pairs:
        if k in obj:
            raise ValueError(f'duplicate JSON key {k!r}')
        obj[k] = v
    return obj


def audit(run):
    run = Path(run).resolve()
    errors, missing, hashes, workers, faults = [], [], {}, [], []
    result = dict(schema=1, run=str(run), ok=False, workers=workers, fatal=faults,
                  errors=errors, missing=missing, sha256=hashes)

    def read(name):
        p = run / name
        if p.is_symlink() or not p.is_file():
            missing.append(name)
            return ''
        raw = p.read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        return raw.decode('utf-8','replace')

    def obj(name):
        try:
            return json.loads(read(name),object_pairs_hook=unique_keys)
        except ValueError as exc:
            errors.append(f'{name}: {exc}')
            return None

    read('finished')
    if (run/'abort').exists() or any(run.glob('afd_abort_*.marker')):
        errors.append('abort marker')
    codes = obj('exit.json')
    result['entry_exit'] = codes
    if codes != dict(pa=0,da=0,ffn=0) or not all(type(v) is int for v in codes.values()):
        errors.append('invalid service entry status')
    idle = sorted(int(v) for v in re.findall(r'No running processes found in NPU (\d+)\b', read('after.npu')))
    result['idle_npus'] = idle
    if idle != list(range(8)):
        missing.append('post-stop idle proof for all eight NPUs')
    mapping = obj('worker_maps.json')
    if not isinstance(mapping,dict) or set(mapping) != set(map(str,range(8))):
        errors.append('worker_maps.json must cover physical NPUs 0..7 exactly')
        return result
    mapped, seen_host, seen_parents = {}, set(), set()
    for card,(role,rank) in enumerate(MAP):
        v = mapping[str(card)]
        if (not isinstance(v,dict) or v.get('role')!=role or
                any(type(v.get(f)) is not int or v[f]<=0 for f in ('pid','ns'))):
            errors.append(f'invalid ownership on NPU {card}')
            continue
        ns,host = v['ns'],v['pid']
        if host in seen_host or ns in mapped:
            errors.append(f'duplicate host or container PID on NPU {card}')
            continue
        seen_host.add(host)
        row = dict(card=card,role=role,rank=rank,host_pid=host,worker=ns,
                   release_line=None,drain_line=None,status_line=None,parent=None,exitcode=None)
        workers.append(row)
        mapped[ns] = row
    for role in ('pa','da','ffn'):
        name = role+'.log'
        lines = read(name).split('\n')
        waits = {}
        for i,line in enumerate(lines,1):
            loc = f'{name}:{i}'
            fault = FATAL.search(line)
            if fault:
                faults.append(dict(at=loc,kind=fault.group(0)))
            m = WAIT.search(line)
            if m:
                pp,count = map(int,m.groups())
                if pp in waits or count!=1 or pp in mapped:
                    errors.append(f'{loc} unexpected worker wait')
                waits[pp]=i
            m = ACTION.search(line)
            if m:
                pid,what,rank = m.groups()
                row = mapped.get(int(pid))
                if not row or row['role']!=role or row['rank']!=int(rank):
                    errors.append(f'{loc} worker/role/rank mismatch')
                    continue
                drained = what.startswith('Flash')
                key = 'drain_line' if drained else 'release_line'
                if row[key] is not None or (drained and role!='ffn'):
                    errors.append(f'{loc} duplicate or unexpected {key}')
                row[key]=i
            m = STATUS.search(line) or PRIOR.search(line)
            if not m:
                if 'AFD_STOP8' in line:
                    errors.append(f'{loc} invalid child marker')
                continue
            pp,child,code = m.groups()
            pp,child = int(pp),int(child)
            row = mapped.get(child)
            if not row or row['role']!=role or row['status_line'] is not None:
                errors.append(f'{loc} duplicate or unmapped child={child}')
                continue
            if pp not in waits or pp in seen_parents or pp in mapped:
                errors.append(f'{loc} parent={pp} not tied to one shutdown')
            seen_parents.add(pp)
            row.update(status_line=i,parent=pp,exitcode=None if code=='None' else int(code))
            if code!='0':
                errors.append(f'{loc} child={child} exit={code}')
        if len(waits)!=sum(1 for r,_ in MAP if r==role):
            missing.append(name+' one executor wait per worker')
        if len(waits)>0 and not set(waits).issubset(seen_parents):
            missing.append(name+' unmatched executor wait')
    for row in workers:
        pid = row['worker']
        rel = row['release_line']
        if not rel:
            missing.append(f'{pid} CAM owner release')
        if row['role']=='ffn':
            if not row['drain_line']:
                missing.append(f'{pid} Flash receiver drain')
            elif rel and row['drain_line'] >= rel:
                errors.append(f'{pid} receiver retired after CAM release')
        if not row['status_line']:
            missing.append(f'{pid} child exit')
        elif rel and row['status_line']<=rel:
            errors.append(f'{pid} exit before CAM release')
    result.update(owners=sum(bool(r['release_line']) for r in workers),
                  f_drained=sum(bool(r['drain_line']) for r in workers),
                  exits_observed=sum(r['exitcode'] is not None for r in workers),
                  exits_zero=sum(r['exitcode']==0 for r in workers))
    result['ok'] = not (errors or missing or faults) and result['exits_zero']==8
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--output',type=Path,help='default <run>/stop8.control.json, must be new')
    args = parser.parse_args()
    dst = args.output or args.run / 'stop8.control.json'
    report = audit(args.run)
    with dst.open('x',encoding='utf-8') as out:
        json.dump(report,out,indent=2)
        out.write('\n')
    print(json.dumps(dict(output=str(dst),ok=report['ok'],owners=report.get('owners'),
                          f_drained=report.get('f_drained'),exits_zero=report.get('exits_zero'),
                          missing=len(report['missing']),errors=len(report['errors']),fatal=len(report['fatal']))))
    return 0 if report['ok'] else 1


if __name__=='__main__':
    os.umask(0o077)
    sys.exit(main())
