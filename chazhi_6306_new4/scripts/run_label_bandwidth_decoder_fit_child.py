import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from label_bandwidth_decoder_fit_once import run
if __name__=="__main__":print(run(),flush=True)