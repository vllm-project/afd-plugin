import json,time,threading,urllib.request,urllib.error,concurrent.futures,traceback,datetime,re
from pathlib import Path
now=time.perf_counter
def wall():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='milliseconds')
def put(path,obj):
    with path.open('x') as f:json.dump(obj,f,separators=(',',':'))
def main(R,listen,ports):
    ids=json.loads((R/'ids.json').read_text())
    assert len(ids)==26 and all(len(x)==16384 for x in ids)
    config=dict(n=25,warmup=1,input=16384,output=1024,interval_ms=384.615,max_concurrency=25,pa_max_tokens=1,da_max_tokens=1024,ignore_eos=True,temperature=0,timeout=600,pa_budget=2048,da_budget=512)
    put(R/'workload.json',config)
    def check():
        assert not (R/'abort').exists() and not (R/'exit.json').exists()
        assert time.time()-(R/'heartbeat').stat().st_mtime<35
        owners=listen()
        assert all(k in owners for k in ports.values())
    def wire(i,role,kv):
        n=1 if role=='pa' else 1024
        d=dict(model='dsv41-flash',prompt=ids[i],max_tokens=n,min_tokens=n,stream=role=='da',temperature=0,ignore_eos=True,kv_transfer_params=kv)
        if role=='da':d['stream_options']=dict(include_usage=True)
        return urllib.request.Request('http://127.0.0.1:'+str(ports[role])+'/v1/completions',data=json.dumps(d,separators=(',',':')).encode(),headers={'Content-Type':'application/json'})
    pas=[wire(i,'pa',dict(do_remote_decode=True,do_remote_prefill=False,remote_engine_id=None,remote_block_ids=None,remote_host=None,remote_port=None)) for i in range(26)]
    def pair(i,due):
        tag='warmup' if i==0 else 'req%02d'%i
        row=dict(index=i,due=due,ok=False,stage='pending')
        chunks=[]
        try:
            op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if due>now():time.sleep(max(0,due-now()))
            if (R/'abort').exists() or (R/'exit.json').exists():raise RuntimeError('aborted')
            row.update(stage='pa',sent_cst=wall(),start=now())
            with op.open(pas[i],timeout=600) as resp:
                row['pa_status']=resp.status
                pa=json.loads(resp.read())
            row['pa_end']=now()
            row['pa_usage']=pa['usage']
            kv=pa['kv_transfer_params']
            row.update(blocks=len(kv['remote_block_ids']),pa_id=pa['id'],pa_engine=kv['remote_engine_id'])
            assert kv['do_remote_prefill'] and row['blocks'] and row['pa_engine'] and pa['usage']['prompt_tokens']==16384 and pa['usage']['completion_tokens']==1
            da=wire(i,'da',kv)
            row.update(stage='da',da_start=now())
            pieces=[]
            with op.open(da,timeout=600) as resp:
                row['da_status']=resp.status
                for line in resp:
                    t=now()
                    if t-row['da_start']>600:raise TimeoutError()
                    if not line.startswith(b'data:'):continue
                    data=line[5:].strip()
                    if data==b'[DONE]':
                        row['done']=True
                        break
                    x=json.loads(data)
                    if 'error' in x:raise RuntimeError(str(x)[:360])
                    if x.get('usage'):row['da_usage']=x['usage']
                    if x.get('choices'):
                        c=x['choices'][0]
                        if c.get('text'):
                            chunks.append(t)
                            pieces.append(c['text'])
                        if c.get('finish_reason'):row.update(reason=c['finish_reason'],da_id=x.get('id'))
            row['end']=now()
            usage=row.get('da_usage',{})
            assert row.get('done') and row.get('reason')=='length' and usage.get('prompt_tokens')==16384 and usage.get('completion_tokens')==1024 and len(chunks)>1, str(usage)
            row.update(first=chunks[0],last=chunks[-1],nchunks=len(chunks),stage='done',ok=True)
            put(R/(tag+'.output.json'),dict(text=''.join(pieces),chunks=chunks))
        except Exception as exc:
            row['error']=repr(exc)[:450]
            if isinstance(exc,urllib.error.HTTPError):row['body']=exc.read(640).decode(errors='replace')
            traceback.print_exc()
        finally:
            row.setdefault('end',now())
            put(R/(tag+'.json'),row)
            print(wall(),tag,row['stage'],row['ok'],row.get('nchunks'),row.get('error',''),flush=True)
        return row
    check()
    print(wall(),'starting warmup',flush=True)
    warm=pair(0,now())
    assert warm['ok'],warm
    for role in ['pa','da']:
        log=(R/(role+'.log')).read_text(errors='replace')
        assert 'ACL graph replay is active' in log and 'Capturing CUDA graphs (FULL)' in log, role
        assert not re.search('507015|aicore (?:error|exception)|out of memory|Segfault encountered',log,re.I),role
        if role=='da':assert 'External prefix cache hit rate: 100.0%' in log
    check()
    with concurrent.futures.ThreadPoolExecutor(max_workers=25) as pool:
        base=now()+0.25
        put(R/'formal.start',dict(base=base,date=wall()))
        jobs=[]
        for i in range(1,26):
            due=base+(i-1)/2.6
            if due-now()>0.05:time.sleep(max(0,due-now()-0.05))
            if (R/'abort').exists() or (R/'exit.json').exists() or any(j.done() and not j.result()['ok'] for j in jobs):break
            jobs.append(pool.submit(pair,i,due))
        rows=[j.result() for j in jobs]
    put(R/'formal.json',rows)
    assert len(rows)==25 and all(r['ok'] for r in rows)
    (R/'bench.ok').touch()
