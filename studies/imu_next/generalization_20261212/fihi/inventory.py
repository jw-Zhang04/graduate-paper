"""Read both compressed CSV members in blocks and keep only central source rows."""
from argparse import ArgumentParser
import zlib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pc
from fetch import F, CACHE, FILES, complete

COLUMNS={'imu':['acc_x','acc_y','acc_z','gyr_x','gyr_y','gyr_z'],
         'high':[f'{i}_{i+1}' for i in range(20,96)]}
KEY=['person','class_id','trial']
FRAME=300


def batches(name):
    _,size,raw=FILES[name]
    assert complete(name,size)
    cols=COLUMNS[name]+['participant_id','activity_id']
    opts=pc.ConvertOptions(column_types={c:pa.float64() for c in COLUMNS[name]}|
                            {c:pa.int32() for c in cols[-2:]})
    readopts=pc.ReadOptions(column_names=cols,block_size=4*1024**2,use_threads=False)
    unpack=zlib.decompressobj(-15)
    total=0
    carry=b''
    with (CACHE/(name+'.deflate')).open('rb') as h:
        for chunk in iter(lambda:h.read(4*1024**2), b''):
            data=unpack.decompress(chunk)
            if not total:
                header,_,data=data.partition(b'\n')
                assert header.decode('utf-8-sig').strip().split(',')==cols
                total=len(header)+1
            total+=len(data)
            data=carry+data
            j=data.rfind(b'\n')+1 if h.tell()<size else len(data)
            assert j
            carry=data[j:]
            frame=pc.read_csv(pa.py_buffer(memoryview(data)[:j]),read_options=readopts,convert_options=opts)
            assert frame.num_columns==len(cols) and all(c.null_count==0 for c in frame.columns[-2:])
            yield frame.to_pandas(split_blocks=True,use_threads=False)
    assert not carry and unpack.eof and not unpack.unused_data and total==raw


def series(name):
    last=None
    parts=[]
    for df in batches(name):
        pid=df.participant_id.to_numpy()
        act=df.activity_id.to_numpy()
        starts=np.flatnonzero(np.r_[True,(pid[1:]!=pid[:-1])|(act[1:]!=act[:-1])])
        vals=df[COLUMNS[name]].to_numpy()
        for a,b in zip(starts,np.r_[starts[1:],len(pid)]):
            key=(int(pid[a])//100-1000,int(act[a]),int(pid[a])%100)
            if last is not None and last!=key:
                yield last,np.concatenate(parts)
                parts=[]
            parts.append(vals[a:b].copy())
            last=key
    if parts: yield last,np.concatenate(parts)


def inventory(name):
    rows=[]
    keep=[]
    offset=0
    for idx,(key,values) in enumerate(series(name)):
        n=len(values)
        # Nearest 300-row grid location to (n-900)/2, with ties taken earlier.
        start=((n-3*FRAME+FRAME-1)//(2*FRAME))*FRAME if n>=3*FRAME else -1
        ok=start>=0 and np.isfinite(values).all()
        rows.append((*key,idx,offset,n,start,int(ok),int((~np.isfinite(values)).sum())))
        if ok:
            keep.append(values[start:start+3*FRAME].copy())
        else:
            keep.append(np.full((3*FRAME,values.shape[1]),np.nan))
        offset+=n
        if (idx+1)%100==0: print(name,idx+1,offset,flush=True)
    d=pd.DataFrame(rows,columns=KEY+['block','offset','n_rows','start','eligible','invalid'])
    print(name,'rows',offset,'blocks',len(d),'unique keys',len(d.drop_duplicates(KEY)),
          'people',d.person.nunique(),'classes',d.class_id.nunique(),'eligible blocks',d.eligible.sum(),
          'not divisible by 300',sum(d.n_rows%FRAME!=0),flush=True)
    print(d.groupby('trial').n_rows.agg(['min','max','count','sum']))
    p=F/(name+'_blocks.csv')
    if p.exists(): pd.testing.assert_frame_equal(pd.read_csv(p),d)
    else: d.to_csv(p,index=False)
    np.savez(CACHE/(name+'_central.npz'),keys=d[KEY].to_numpy(),x=np.stack(keep))


def compare():
    a,b=(pd.read_csv(F/(tag+'_blocks.csv')) for tag in COLUMNS)
    for d in [a,b]:
        assert not d.duplicated(KEY).any()
    template=pd.MultiIndex.from_product([range(1,16),range(20),[1,2]],names=KEY).to_frame(index=False)
    p=(template.merge(a,on=KEY,how='outer',validate='1:1')
       .merge(b,on=KEY,how='outer',suffixes=('_imu','_high'),validate='1:1'))
    p['eligible']=((p.eligible_imu==1)&(p.eligible_high==1)&(p.n_rows_imu==p.n_rows_high)).astype(int)
    p['record']=np.arange(len(p))
    print('alignment',len(p),p.eligible.sum(),'matching file order',(p.block_imu==p.block_high).sum())
    print('ratio',(p.n_rows_high/p.n_rows_imu).describe())
    if not p.eligible.all(): print(p[p.eligible==0].head(10).to_string(index=False))
    p.to_csv(F/'records.csv',index=False)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('part',choices=['imu','high','compare','all'])
    args=parser.parse_args()
    for tag in COLUMNS:
        if args.part in ['all',tag]: inventory(tag)
    if args.part in ['compare','all']: compare()
