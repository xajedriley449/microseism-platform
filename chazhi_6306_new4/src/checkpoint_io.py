"""new3矩形域检查点协议：任何字段缺失或不匹配均拒绝。"""
import hashlib,json
from pathlib import Path
import numpy as np,torch

def _hash(a):return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()
def protocol(data,model,seed):
    cfg=json.loads((Path(__file__).resolve().parents[1]/"config/domain.json").read_text(encoding="utf8"))
    selected="\n".join(data.source_rows)
    spec={"domain_id":data.metadata["domain_id"],"source_sha256":data.metadata["source_sha256"],"selected_source_rows_sha256":hashlib.sha256(selected.encode()).hexdigest(),"grid_hash":_hash(np.r_[data.x_edges,data.y_edges,data.z_edges]),"energy_edges_j":cfg["energy_edges_j"],"splits":cfg["splits"],"history":cfg["history"],"preprocessing":"r1_raw;r3_mean;r7_mean;base=(recent3+train_mean)/4;7xrolling3_log1p;XY80m_conservative;true_XZ_YZ","model":model,"seed":int(seed),"code_version":"rect5m_xyz_main_v1"}
    spec["protocol_sha256"]=hashlib.sha256(json.dumps(spec,sort_keys=True,ensure_ascii=False).encode()).hexdigest();return spec
def save(path,model,payload,spec):torch.save({"state_dict":model.state_dict(),"protocol":spec,"complete":True,**payload},path)
def load(path,model,spec,device):
    q=torch.load(path,map_location=device,weights_only=False)
    if not q.get("complete") or q.get("protocol")!=spec:raise RuntimeError(f"拒绝不完整或协议不匹配检查点: {path}")
    model.load_state_dict(q["state_dict"])
    for k in ("valid","valid3","log_area","log_thickness"):
        if hasattr(model,k) and not torch.isfinite(getattr(model,k).float()).all():raise RuntimeError(f"几何buffer无效: {k}")
    return q