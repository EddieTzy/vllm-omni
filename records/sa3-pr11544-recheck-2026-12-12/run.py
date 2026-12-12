import subprocess,time,json,urllib.request,traceback
from pathlib import Path
root=Path('/home/tzy/sa3-pr11544-recheck');out=root/'out'
image='vllm/vllm-omni:nightly'
for pair in range(4):
    for arm in (['base','head'] if pair%2==0 else ['head','base']):
        name=f'sa3-pr11544-{arm}-{pair}'
        logfile=out/f'{arm}-{pair}-server.log'
        cmd=['sudo','-n','docker','run','-d','--name',name,'--gpus','all','--network','host','--ipc','host','-v',f'{root}:/study','-w',f'/study/{arm}','-e',f'PYTHONPATH=/study/{arm}','-e','HF_HUB_OFFLINE=1','-e','OMP_NUM_THREADS=4','--entrypoint','vllm',image,'serve','/study/model','--omni','--model-class-name','StableAudio3Pipeline','--enforce-eager','--trust-remote-code','--host','127.0.0.1','--port','18785']
        print('START',arm,pair,flush=True)
        subprocess.run(cmd,check=True)
        try:
            for attempt in range(180):
                state=subprocess.check_output(['sudo','-n','docker','inspect','-f','{{.State.Running}}',name],text=True).strip()
                if state!='true':raise RuntimeError('server exited')
                try:
                    with urllib.request.urlopen('http://127.0.0.1:18785/v1/models',timeout=2) as r:
                        if r.status==200:break
                except Exception:time.sleep(2)
            else:raise RuntimeError('server startup timeout')
            with (out/f'{arm}-{pair}.jsonl').open('w') as f:
                subprocess.run(['sudo','-n','docker','exec',name,'python','/study/client.py',arm,str(pair)],stdout=f,stderr=subprocess.STDOUT,check=True)
            print('COMPLETE',arm,pair,flush=True)
        finally:
            with logfile.open('w') as f:subprocess.run(['sudo','-n','docker','logs',name],stdout=f,stderr=subprocess.STDOUT)
            subprocess.run(['sudo','-n','docker','stop','-t','15',name],check=False)
print('ALL_COMPLETE',flush=True)
