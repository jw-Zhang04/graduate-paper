"""Capture only verified completed cell evidence, immutable snapshots. No score inspection."""
from pathlib import Path
import argparse,json,hashlib,zipfile
D=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--cells',nargs='+');ap.add_argument('--out',required=True);a=ap.parse_args()
 out=Path(a.out).resolve();assert not out.exists()
 eps=sorted(D.glob('endpoints/*/COMPLETE.json'))
 eps=[p.parent for p in eps if not a.cells or p.parent.name in a.cells]
 if a.cells:assert {p.name for p in eps}==set(a.cells)
 assert eps
 paths=[D/x for x in ('PROTOCOL.md','prepare.py','run.py','score.py','gradient_audit.py','checkpoint.py','REPLAY.md','prepare_replay.py')]
 paths.extend(sorted(D.glob('prepared/*_receipt.json')))
 for ep in eps:
  r=json.loads((ep/'COMPLETE.json').read_text())
  assert r['models']==4 and r['updates']==4800 and r['target_pack_sha256']==sha(ep/'train_targets.npz') and r['logits_sha256']==sha(ep/'validation_logits.npz')
  for x in ('P3','M6','S6','Qhalf'):
   v=json.loads((ep/f'{x}.json').read_text());assert v['pt_sha256']==sha(ep/f'{x}.pt') and v['logits_sha256']==sha(ep/f'{x}.npy') and v['replay_bit_equal']
  paths.extend(sorted(p for p in ep.iterdir() if p.is_file()))
  grad=D/'gradient_audits'/f'{ep.name}.csv'
  if grad.is_file():paths.append(grad)
 manifest={str(p.relative_to(D)):dict(sha256=sha(p),bytes=p.stat().st_size) for p in paths}
 with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
  for p in paths:z.write(p,arcname=str(p.relative_to(D)))
  z.writestr('CHECKPOINT.json',json.dumps(dict(cells=[p.name for p in eps],files=manifest,completed_scope_only=True),indent=2))
 with zipfile.ZipFile(out) as z:
  assert z.testzip() is None and set(z.namelist())==set(manifest)|{'CHECKPOINT.json'}
  for k,v in manifest.items():assert len(b:=z.read(k))==v['bytes'] and hashlib.sha256(b).hexdigest()==v['sha256']
 print('CHECKPOINT',out,out.stat().st_size,sha(out),'members',len(manifest)+1,'cells',len(eps),flush=True)
if __name__=='__main__':main()
