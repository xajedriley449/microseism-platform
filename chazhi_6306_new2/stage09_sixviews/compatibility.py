"""仅允许已知版本迁移到本次I/O修复；数据、模型和实验设置仍严格核验。"""
from .utils import PACKAGE, identity, read_json, write_json


def resume_identity(fixed, protocol_path):
    current = identity(fixed)
    if not protocol_path.exists():
        return current
    old = read_json(protocol_path)
    if old['identity'] == current:
        return current
    manifest = read_json(PACKAGE / 'checkpoint_compatibility.json')
    if fixed['code_sha256'] != manifest['patched_code_sha256']:
        raise ValueError('本地源码与已验证修复版不同，拒绝自动迁移断点。')
    if old.get('code_sha256') not in manifest['legacy_code_sha256'].values():
        raise ValueError('旧源码不属于已验证兼容版本；原结果保留。')
    candidate = dict(fixed, code_sha256=old['code_sha256'])
    if identity(candidate) != old['identity'] or any(old.get(k) != v for k, v in candidate.items()):
        raise ValueError('除I/O补丁之外，数据/配置/划分/尺度有变化，不能沿用旧断点。')
    record = {'patch': 'windows-checkpoint-v2', 'retained_identity': old['identity'],
              'current_code_identity': current, 'original_code_sha256': old['code_sha256'],
              'runtime_code_sha256': fixed['code_sha256'],
              'scope': '断点存储、恢复、Windows JSON重试和CUDA设备编号修复；原实验协议保持不变'}
    dest = protocol_path.parent / 'runtime_patch_v2.json'
    if not dest.exists() or read_json(dest) != record:
        write_json(dest, record)
    print('已核验兼容的I/O修复：保留原实验身份与已完成训练。', flush=True)
    return old['identity']
