"""Client view of PA outstanding vs stable 25-stream decode; no proof of F activity."""
import csv,json,statistics,hashlib,sys
from collections import defaultdict
from pathlib import Path

def load(f):return json.loads(f.read_text(encoding='utf8'))
def write(f,items):
    with f.open('w',newline='',encoding='utf8') as stream:
        w=csv.DictWriter(stream,fieldnames=list(items[0]))
        w.writeheader();w.writerows(items)
def report(loc, dest=None):
    d=loc/'run'
    r=load(d/'formal.json')
    assert len(r)==25 and sorted(x['index'] for x in r)==list(range(1,26))
    assert all(x['ok'] and x['blocks'] and x['da_usage']['completion_tokens']==1024 and x['da_usage']['prompt_tokens']==16384 for x in r)
    ids=load(d/'ids.json')
    assert len(ids)==26 and len(set(tuple(i) for i in ids[1:]))==25
    last_p=max(x['pa_end'] for x in r)
    start=min(x['start'] for x in r)
    first=max(x['first'] for x in r);last=min(x['last'] for x in r)
    end=max(x['last'] for x in r)
    stable=max(first,last_p)
    # A fast early request can finish before all 25 streams become live.
    overlap=max(0.,last-stable)
    # Client finish and start times only. This is a proxy for mixed work.
    pa=[]
    for x in sorted(r,key=lambda x:x['start']):
        if pa and x['start']<=pa[-1][1]:
            pa[-1][1]=max(pa[-1][1],x['pa_end'])
        else:
            pa.append([x['start'],x['pa_end']])
    by_phase=defaultdict(list)
    calls=[]
    steady=defaultdict(list)
    for x in r:
        i=x['index']; out=load(d/f'req{i:02d}.output.json')
        chunks=out['chunks']
        assert len(chunks)==x['nchunks'] and chunks==sorted(chunks) and chunks[0]==x['first'] and chunks[-1]==x['last']
        dense=(len(chunks)==1024)
        calls.append(dict(request=i,chunks=len(chunks),prompt_hash=hashlib.sha256(json.dumps(ids[i]).encode()).hexdigest(),
                         text_hash=hashlib.sha256(out['text'].encode()).hexdigest()))
        for a,b in zip(chunks,chunks[1:]):
            if a>=stable and b<=last:label='pure25'
            elif a>=max(last,last_p):label='tail'
            elif any(a>=l and b<=u for l,u in pa):label='PA_outstanding'
            else:label='transition'
            by_phase[label].append((i,(b-a)*1e3,dense))
            if label=='pure25':steady[i].append((b-a)*1e3)
    summary=[]
    for k,v in sorted(by_phase.items()):
        ds=[u for i,u,dense in v]
        item=dict(tag=loc.name,phase=k,requests=len({i for i,u,dense in v}),gaps=len(v),all_1024=all(dense for i,u,dense in v),mean_gap_ms=round(statistics.mean(ds),5),median_gap_ms=round(statistics.median(ds),5),p95_gap_ms=round(statistics.quantiles(ds,n=20,method='inclusive')[18] if len(ds)>1 else ds[0],5),seconds_until_PA_idle=round(last_p-start,5),pure25_duration_s=round(overlap,5),tail_duration_s=round(max(0,end-max(last,last_p)),5))
        summary.append(item)
    for r in calls:
        seq=steady[r['request']]
        r.update(pure25_gaps=len(seq),pure25_gap_ms=round(statistics.mean(seq),6) if seq else None)
    if dest is None:
        dest=Path('business');dest.mkdir(exist_ok=True)
    write(dest/(loc.name+'_requests.csv'),calls)
    write(dest/(loc.name+'_phases.csv'),summary)
    print(loc.name,'stable seconds',round(overlap,3),'per stage',[(z['phase'],z['gaps'],z['mean_gap_ms'],z['p95_gap_ms'],z['all_1024']) for z in summary])
    return calls
if __name__=='__main__':
    ref=None
    for loc in map(Path,sys.argv[1:]):
        c=report(loc)
        if ref is not None:
            assert [r['prompt_hash'] for r in c]==[r['prompt_hash'] for r in ref]
            print(loc.name,'matching response text',sum(a['text_hash']==b['text_hash'] for a,b in zip(c,ref)),'of 25')
        else:ref=c
