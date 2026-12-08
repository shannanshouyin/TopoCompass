"""Explicit resume after quota restoration. Serializes launchers; no secrets in logs."""
import fcntl,os,subprocess,time,sys
from .common import PROJECT,ROOT,write
ROOT.mkdir(parents=True,exist_ok=True)
launcher_lock=(ROOT/'launcher.lock').open('a');fcntl.flock(launcher_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
probe=(ROOT/'campaign.lock').open('a')
try:fcntl.flock(probe,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError:raise SystemExit('English GT campaign is already running')
fcntl.flock(probe,fcntl.LOCK_UN)
if (ROOT/'PAUSE').exists() or (ROOT/'evaluation/PAUSE').exists():raise SystemExit('Paused deliberately; inspect PAUSE before resuming')
with (ROOT/'campaign.log').open('a') as log:
 proc=subprocess.Popen([os.environ.get('GT_BUILD_PYTHON',sys.executable),'-m','gt_experience.campaign'],cwd=str(PROJECT),env=dict(os.environ,PYTHONPATH=str(PROJECT),PYTHONUNBUFFERED='1'),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
for _ in range(100):
 if proc.poll() is not None:raise SystemExit('Campaign stopped during startup; inspect campaign.log')
 try:fcntl.flock(probe,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(probe,fcntl.LOCK_UN)
 except BlockingIOError:break
 time.sleep(.1)
else:raise SystemExit('Campaign startup not confirmed; inspect process before retrying')
write(ROOT/'launcher.json',{'pid':proc.pid,'started_unix':time.time()});print('Started English GT build -> failure evaluation campaign:',proc.pid)
