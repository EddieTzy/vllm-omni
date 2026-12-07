import json
import statistics
import sys
for line in open(sys.argv[1]):
    if not line.startswith('{"c":'):
        continue
    row=json.loads(line)
    baseline=statistics.median(row['times_us'][0])
    for group,times,ok in zip(['stock','inline-2','inline-4','inline-8','shared-map-8'],
                              row['times_us'],row['bit_equal']):
        median=statistics.median(times)
        print(f"{row['step']:2} {group:12} {median:7.2f} us {100*(median/baseline-1):+6.2f}% exact={ok}")
