import sys,json,hashlib,subprocess
from pathlib import Path
a=sys.argv[1]
for g in map(json.loads,open(a+'.jsonl')):
    if g['c']==0:continue
    for j,r in enumerate(g['rows']):
        base=f"{g['key']}-{j}"
        src=Path(a,base+'.pcm')
        dst=Path('generated',a,base+'.flac')
        dst.parent.mkdir(exist_ok=True,parents=True)
        if not dst.exists():
            assert hashlib.sha256(src.read_bytes()).hexdigest()==r['sha']
            subprocess.run(['ffmpeg','-loglevel','error','-f','s16le','-ar','24000','-ac','1','-i',str(src),'-map_metadata','-1',str(dst)],check=True)
        buf=subprocess.check_output(['ffmpeg','-loglevel','error','-i',str(dst),'-f','s16le','-'])
        assert len(buf)==round(r['d']*48000) and hashlib.sha256(buf).hexdigest()==r['sha']
print(a,'verified',len(list(Path('generated',a).glob('*.flac'))))
