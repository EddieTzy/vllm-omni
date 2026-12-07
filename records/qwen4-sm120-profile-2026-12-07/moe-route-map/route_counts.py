import sys
import numpy as np
routes = np.load(sys.argv[1])['experts']
for pos in (0,7,15):
    for group in (1,2,4,8):
        counts = [sum(np.unique(routes[start:start+group,pos,layer]).size
                      for start in range(0,8,group)) for layer in (0,7,27,39)]
        print(pos,group,counts,'mean',np.mean(counts))
