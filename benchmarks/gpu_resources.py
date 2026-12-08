"""Select by free VRAM only; never inspect utilization or terminate other jobs."""
import subprocess
MIN_FREE_MIB=10000
POLICY='prefer_gpu4_else_max_free_vram_at_least_10000_MiB'
def query_free():
 raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits']).decode()
 return {int(row.split(',')[0]):int(row.split(',')[1]) for row in raw.splitlines() if row.strip()}
def choose_gpu(free,preferred=4,minimum=MIN_FREE_MIB):
 if free.get(preferred,0)>=minimum:return preferred
 eligible=[i for i,n in free.items() if n>=minimum]
 return max(eligible,key=lambda i:(free[i],-i)) if eligible else None
