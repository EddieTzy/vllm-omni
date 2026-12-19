import collections,statistics as s
a=[list(map(int,l.split())) for l in open('gaps.txt')]
print('trace rows',collections.Counter(n for i,n,t in a if 1800<=i<1848))
for size in range(1,9):
    g=[(t-o)/1e6 for (i,n,t),(_,m,o) in zip(a[1:],a) if n==m==size and not 1799<=i<=1850]
    if g:print(size,len(g),round(s.median(g),3))
