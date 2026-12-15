from variants import *
import time,statistics
fs=[baseline,direct,mask,combined]
torch.manual_seed(42)
def invoke(f,x):
 return f(x,1.,50,.95)
for q in [8,32,128,256]:
 x=torch.randn(q,1026,device='cuda',dtype=torch.bfloat16)
 for j in range(12):
  y=x.clone()
  if j%4==0:y[::3]=-torch.inf
  if j%4==1:y.zero_()
  if j%4==2:y[:,1:]=-torch.inf
  if j%4==3:y[::5,0]=torch.nan
  for f in fs:
   torch.cuda.manual_seed(j+50)
   z=invoke(f,y);rng=torch.cuda.get_rng_state()
   if f==baseline: ref,state=z,rng
   else: assert torch.equal(ref,z) and torch.equal(state,rng),(f,j,q)
 for f in fs:
  for i in range(10):invoke(f,x)
 for f in fs:
  ts=[]
  for _ in range(5):
   torch.cuda.synchronize();t=time.perf_counter()
   for i in range(100):invoke(f,x)
   torch.cuda.synchronize();ts.append((time.perf_counter()-t)*1e4)
  print(q,f.__name__,round(statistics.median(ts),2),flush=True)
print('PASS')
