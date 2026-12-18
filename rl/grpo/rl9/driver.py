"""The coordinating process uses the SFT environment for project logging."""
import subprocess
from common import PY,HERE
def run(d,node,step):
    subprocess.run([str(PY),'-u',str(HERE/'coordinator.py'),d.name,str(step)],check=True)
