import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from label_bandwidth_mid_comparison import run
if __name__=="__main__":print(run(),flush=True)