import gzip,json,glob
from collections import Counter
events=json.load(gzip.open(glob.glob('traces/*gz')[0],'rt'))['traceEvents']
annotations=[e for e in events if e.get('cat')=='gpu_user_annotation' and e['name'].startswith('execute_') and e['tid']==7]
mixed=[e for e in annotations if not e['name'].startswith('execute_context_0(')]
kernel='qsa_sparse_paged_gqa_splitk_kernel'
for window in mixed:
    s=window['ts'];end=s+window['dur']
    items=[e for e in events if e.get('cat')=='kernel' and kernel in e['name'] and s-.01<=e['ts'] and e['ts']+e['dur']<=end+.01]
    print(window['name'],len(items), round(sum(e['dur'] for e in items)/1000,2))
