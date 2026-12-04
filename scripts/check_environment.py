"""Check native packages in isolated processes, then use the actual V0 import order."""
import sys,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1]
assert sys.version_info[:2]==(3,7),sys.version
for name in ['torch','torchvision','numpy','habitat','habitat_sim','clip','fastdtw','requests','transformers']:
 subprocess.check_call([sys.executable,'-c',"import importlib; m=importlib.import_module(%r); print(%r,getattr(m,'__version__','import OK'))"%(name,name)],cwd=str(root))
assert subprocess.check_output(['cmake','--version']).decode().splitlines()[0]=='cmake version 3.14.0'
subprocess.check_call([sys.executable,'-m','gpt_vln.runner','--help'],cwd=str(root))
print('V0 entry point and CMake verified')
