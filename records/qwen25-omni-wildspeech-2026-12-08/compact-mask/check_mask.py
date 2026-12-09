import numpy as np
rng=np.random.default_rng(83)
cases=0
for length in [1,7,8,9,17,129]:
    block=np.arange(length)//8
    difference=block[None,:]-block[:,None]
    for batch,heads in [(1,1),(2,16),(4,8)]:
        shape=(batch,heads,length,length)
        full=np.broadcast_to(difference,shape)
        small=difference[None,None]
        for left,right in [(0,0),(0,1),(1,0),(1,1)]:
            a=(full>=-left)&(full<=right)
            b=(small>=-left)&(small<=right)
            assert np.array_equal(a,np.broadcast_to(b,shape))
            cases+=1
print(cases,'broadcast masks matched; mask values only, CPU')
