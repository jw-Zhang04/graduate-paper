"""Package new training endpoints, figures, source score tables, model state and code. No raw inputs or dependencies."""
from pathlib import Path
import hashlib,json,zipfile,os,sys
D=Path(__file__).resolve().parent
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 scope=json.loads((D/'results_full/scope.json').read_text());assert scope['fits']==72 and scope['complete']
 assert len(list(D.glob('endpoints/*/COMPLETE.json')))==18 and (D/'RESULTS_CN.md').is_file()
 import visualize_results;visualize_results.main()
 files=[p for p in D.iterdir() if p.is_file() and p.suffix in {'.py','.md'}]
 for sub in ['prepared','endpoints','gradient_audits','results_full','logit_midpoint']:
  files.extend(p for p in (D/sub).rglob('*') if p.is_file() and (sub!='prepared' or p.name.endswith('_receipt.json')) and not p.name.endswith('partial') and not '__pycache__' in p.parts)
 files=sorted(files); mani={str(p.relative_to(D)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in files}
 for short in (True,False):
  selected=[p for p in files if not short or p.relative_to(D).parts[0]!='endpoints']
  out=D.parent/('HAR25K_SFixed6_paired_72_compact_tables_code.zip' if short else 'HAR25K_SFixed6_paired_72_ALL_20261230.zip'); assert not out.exists()
  with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED,compresslevel=2,allowZip64=True) as zz:
   for p in selected:zz.write(p,str(p.relative_to(D)))
   zz.writestr('MANIFEST.json',json.dumps({str(p.relative_to(D)):mani[str(p.relative_to(D))] for p in selected},indent=2))
  with zipfile.ZipFile(out) as z:
   assert z.testzip() is None
   for k,v in json.loads(z.read('MANIFEST.json')).items():
    raw=z.read(k); assert len(raw)==v['bytes'] and hashlib.sha256(raw).hexdigest()==v['sha256']
  print(out.name,out.stat().st_size,sha(out),len(selected)+1,flush=True)
if __name__=='__main__':main()
