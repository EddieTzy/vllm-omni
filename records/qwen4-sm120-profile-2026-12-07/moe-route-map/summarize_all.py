from statistics import median
import sys, json
for line in open(sys.argv[1]):
    if line.startswith('{"c":'):
        row=json.loads(line)
        a,b=map(median,row['times_us'])
        print(f"{row['step']:2}: {a:7.2f} -> {b:7.2f} us/layer, {100*(b/a-1):+.2f}%, exact={all(row['bit_equal'])}")
