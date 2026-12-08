"""Detach the coordinator from the terminal; use --resume only to clear a deliberate pause."""
import argparse,os,subprocess,sys
from pathlib import Path
from .common import ROOT,read,write
p=argparse.ArgumentParser();p.add_argument('--resume',action='store_true');a=p.parse_args()
if (ROOT/'status.json').exists():
 old=read(ROOT/'status.json');pid=old.get('coordinator_pid')
 try:running=b'v0_full.coordinator' in Path('/proc/%s/cmdline'%pid).read_bytes()
 except OSError:running=False
 if running:print('Coordinator already running:',pid);raise SystemExit(0)
if (ROOT/'PAUSE').exists():
 if not a.resume:raise SystemExit('Paused. Inspect PAUSE and logs, then launch --resume when ready.')
 (ROOT/'PAUSE').unlink()
with (ROOT/'coordinator.log').open('a') as log:
 proc=subprocess.Popen([sys.executable,'-m','v0_full.coordinator'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=dict(os.environ,PYTHONPATH='.',PYTHONUNBUFFERED='1'))
write(ROOT/'launcher.json',{'pid':proc.pid});print('Background coordinator started:',proc.pid)
