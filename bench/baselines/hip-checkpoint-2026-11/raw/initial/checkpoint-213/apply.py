import hashlib,json,os,shutil,sys,tarfile
from pathlib import Path
R=Path(os.environ['R']); C=R/'checkout'; O=R/'checkpoint-213'; sys.path.insert(0,str(R)); import cold_ab
assert cold_ab.source_record(C)['sha256']=='e033ddc02c414f15ec75ab500a534d2747f0b18829d07b09fc7b0deba27ace99','qualified #210 source drift'
D=O/'delta'; assert not D.exists(); D.mkdir();
with tarfile.open(O/'source.tar.gz') as t:
 for member in t.getmembers(): assert (D/member.name).resolve().is_relative_to(D.resolve()),member.name
 t.extractall(D,filter='data')
m=json.loads((D/'build/checkpoint/hardware-delta-manifest.json').read_text())
for row in m['files']:
 s=D/row['path']; p=C/row['path']; assert cold_ab.sha(s)==row['sha256'],row
 if row['expected_base_sha256'] is None: assert not p.exists(),p
 else: assert cold_ab.sha(p)==row['expected_base_sha256'],row
for row in m['files']:
 p=C/row['path']; p.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(D/row['path'],p); assert cold_ab.sha(p)==row['sha256']
shutil.copy2(D/'build/checkpoint/hardware-delta-manifest.json',C/'build/checkpoint/hardware-delta-manifest.json')
r={'delta':m,'source':cold_ab.source_record(C)}; (O/'applied-source-manifest.json').write_text(json.dumps(r,indent=2)+'\n'); print('APPLIED_213',r['source']['sha256'],flush=True)
