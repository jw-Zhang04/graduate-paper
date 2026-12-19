"""Fetch just the released IMU and 20-96 kHz spectrogram table of FiHi v2."""
from pathlib import Path
import io
import struct
import time
import zipfile
import requests

F = Path(__file__).resolve().parent
CACHE = F.parents[5]/'data'/'FiHi_v2'
URL = 'https://zenodo.org/api/records/15347282/files/Processed_data.zip/content'
SIZE = 4409272113
FILES = {
    'imu': ('Processed_data/IMU/processed_IMU.csv', 49669153, 206995554),
    'high': ('Processed_data/Audio/processed_audio_20k-96k.csv', 2019749191, 6389490628),
}


def get(session, a, b):
    r=session.get(URL,headers={'Range':f'bytes={a}-{b}', 'Accept-Encoding':'identity'},
                  stream=True,timeout=(25,75))
    if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {a}-{b}/{SIZE}':
        r.close()
        raise IOError(f'Unexpected response {r.status_code} {r.headers.get("Content-Range")}')
    return r


def complete(name,size):
    path=CACHE/(name+'.deflate')
    ledger=CACHE/(name+'.ranges')
    if not path.is_file() or path.stat().st_size!=size: return False
    if not ledger.exists(): return True
    return int(np_ranges(ledger)[:,1].sum())==size


def np_ranges(ledger):
    import numpy as np
    return np.loadtxt(ledger,dtype=np.int64,ndmin=2)


def retrieve(name, start, size):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from threading import local
    out=CACHE/(name+'.deflate')
    ledger=CACHE/(name+'.ranges')
    if complete(name,size): return
    if not ledger.exists():
        begin=out.stat().st_size if out.exists() else 0
        assert 0<=begin<size
        ledger.write_text(f"0 {begin}\n",encoding="ascii")
    pairs=np_ranges(ledger)
    begin=int(pairs[0,1])
    done=dict(pairs[1:])
    assert len(done)==len(pairs)-1
    block=(8 if name=='imu' else 3)*1024**2
    tasks={a:min(size-a,block) for a in range(begin,size,block)}
    assert all(tasks[a]==m for a,m in done.items())
    if not out.exists(): out.touch()
    assert out.stat().st_size>=max(a+m for a,m in pairs)
    pool=local()

    def piece(a):
        if not hasattr(pool,'client'): pool.client=requests.Session()
        b=a+tasks[a]
        failures=0
        cursor=a
        with out.open('r+b',buffering=0) as dest:
            dest.seek(a)
            while cursor<b:
                before=cursor
                try:
                    with get(pool.client,start+cursor,start+b-1) as r:
                        for data in r.iter_content(64*1024):
                            assert cursor+len(data)<=b
                            written=dest.write(data)
                            assert written==len(data)
                            cursor+=len(data)
                    if cursor!=b: raise IOError('incomplete range')
                except (requests.RequestException,IOError) as exc:
                    failures=failures+1 if before==cursor else 1
                    if failures>5: raise
                    print(name,cursor,str(exc)[:100],'retry',failures,flush=True)
                    time.sleep(5*failures)
        return a

    todo=[a for a in tasks if a not in done]
    started=time.monotonic()
    total=0
    failed=[]
    with ThreadPoolExecutor(max_workers=7) as workers, ledger.open('a',encoding='ascii') as log:
        jobs=[workers.submit(piece,a) for a in todo]
        for job in as_completed(jobs):
            if job.exception() is not None:
                failed.append(str(job.exception())[:160])
                continue
            a=job.result()
            print(a,tasks[a],file=log,flush=True)
            total+=tasks[a]
            rate=total/1e6/max(time.monotonic()-started,.01)
            print(name,begin+sum(done.values())+total,'/',size,round(rate,3),'MB/sec',flush=True)
    if failed: raise IOError(f'{len(failed)} ranges need retry. {failed[0]}')
    assert complete(name,size)


def main():
    CACHE.mkdir(exist_ok=True)
    if all(complete(k,v[1]) for k,v in FILES.items()):
        print('FiHi processed members already cached')
        return
    with requests.Session() as s:
        with get(s,SIZE-10000,SIZE-1) as r:
            tail=r.content
        with zipfile.ZipFile(io.BytesIO(tail)) as z:
            for name,(file,compressed,raw) in FILES.items():
                entry=z.getinfo(file)
                assert (entry.compress_type,entry.compress_size,entry.file_size)==(8,compressed,raw)
                p=SIZE-len(tail)+entry.header_offset
                with get(s,p,p+511) as r:
                    head=r.content
                assert head[:4]==b'PK\x03\x04'
                n,m=struct.unpack_from('<HH',head,26)
                assert head[30:30+n].decode()==file
                retrieve(name,p+30+n+m,compressed)


if __name__=='__main__':
    main()
