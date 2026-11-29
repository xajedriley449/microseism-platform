from pathlib import Path
import json

def write_viewer(data,path):
    template=(Path(__file__).parent/'viewer_template.html').read_text(encoding='utf-8')
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False).replace('</','<\\/')
    Path(path).write_text(template.replace('__PAYLOAD__',payload),encoding='utf-8')
