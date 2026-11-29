from pathlib import Path
import json
p=Path(__file__).resolve().parents[1]/'registries/model_registry.json'
print(json.dumps(json.loads(p.read_text(encoding='utf8')),ensure_ascii=False,indent=2))
