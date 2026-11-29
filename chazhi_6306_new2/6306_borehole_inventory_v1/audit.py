"""6306当前背景窗口内钻孔名称清点。该窗口不是最终研究域。"""
from pathlib import Path
import json, math, csv, hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image

ROOT=Path(__file__).resolve().parent
inp=ROOT/'inputs'
reg=json.loads((inp/'registration.json').read_text(encoding='utf-8'))
cfg=reg['world_to_face_local']; a=math.radians(cfg['clockwise_degrees'])
rot=np.array([[math.cos(a),math.sin(a)],[-math.sin(a),math.cos(a)]])
matrix=np.array(reg['cad_to_world_column_vector_matrix']); translation=np.array(reg['cad_to_world_translation_m'])
records=json.loads((inp/'cad_name_records.json').read_text(encoding='utf-8'))
four={r['borehole_id']:r for r in json.loads((inp/'verified_four_collars.json').read_text(encoding='utf-8'))}
files=json.loads((inp/'file_presence.json').read_text(encoding='utf-8'))
rows=[]
for r in records:
    name=r['text']; world=matrix@np.array(r['cad_wcs_xyz'][:2])+translation
    u,v=rot@(world-np.array(cfg['origin_world_xy_m']))
    category='已读4孔' if name in four else ('明确标注致裂孔' if '致裂孔' in name else '其他孔号待读')
    found=name+'.dwg' in files['additional_exact_name_dwg_files']
    rows.append({'cad_name':name,'category':category,'cad_handle':r['top_handle'],'cad_layer':r['layer'],
                 'name_anchor_u_m':float(u),'name_anchor_v_m':float(v),
                 'position_kind':'text_anchor_not_surveyed_collar',
                 'same_name_dwg_present':found or name in four,
                 'additional_dwg_filename':name+'.dwg' if found else '',
                 'file_relation':'同名文件；须打开表头核实实际孔号与坐标' if found else ('已读DXF并核对孔口' if name in four else '本轮未确定对应柱状图'),
                 'source_member':r['source_export_member']})
rows.sort(key=lambda r:(r['category'],r['name_anchor_u_m']))
with (ROOT/'cad_borehole_name_inventory.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(ROOT/'cad_borehole_name_inventory.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
(ROOT/'additional_dwg_to_convert.txt').write_text('\n'.join(files['additional_exact_name_dwg_files'])+'\n',encoding='utf-8-sig')
assert len(rows)==24 and sum(r['category']=='其他孔号待读' for r in rows)==14
assert all(r['same_name_dwg_present'] for r in rows if r['category']=='其他孔号待读')
assert sum(r['category']=='明确标注致裂孔' for r in rows)==6
for p in [Path('/root/.local/share/fonts/CodexCJK.ttf'),Path('C:/Windows/Fonts/msyh.ttc')]:
    if p.exists():
        font_manager.fontManager.addfont(str(p));plt.rcParams['font.family']=font_manager.FontProperties(fname=str(p)).get_name();break
plt.rcParams['axes.unicode_minus']=False
fig,ax=plt.subplots(figsize=(13,10.3),dpi=180)
fig.subplots_adjust(left=.08,right=.97,bottom=.17,top=.84)
fig.text(.08,.95,'6306周边钻孔清点：4孔是首批，周边还有更多资料',fontsize=19,weight='bold',color='#21394b')
fig.text(.08,.91,'当前背景窗口内：18个未标注为致裂孔的孔号（4已读 + 14待读）｜6个明确致裂孔号',fontsize=11,color='#5d6870')
ext=json.loads((inp/'background_extent.json').read_text(encoding='utf-8'))
ax.imshow(Image.open(inp/'background.png'),extent=ext['extent_uv_m'],origin=ext['origin'],alpha=.65)
styles={'已读4孔':('#16757b','o'),'其他孔号待读':('#b87921','D'),'明确标注致裂孔':('#a55269','^')}
offsets={'补37':(-45,-19),'补30':(-35,-20),'170':(10,8),'东30':(10,8),
         'L10-D2':(-57,11),'补34':(12,-18),'补48':(13,-15),'2-2':(-25,12),
         'D6306-5(致裂孔)':(-35,14),'D6306-1(致裂孔)':(-40,-28),
         'D6306-3(致裂孔)':(-33,23),'D6306-2(致裂孔)':(-4,30),
         'D6306-6(致裂孔)':(10,-30),'D6306-4(致裂孔)':(10,12),'O2-D7':(8,-22)}
shown=set()
for r in rows:
    name=r['cad_name'];cat=r['category'];col,marker=styles[cat]
    if name in four:u,v=four[name]['local_u_m'],four[name]['local_v_m']
    else:u,v=r['name_anchor_u_m'],r['name_anchor_v_m']
    labels={'已读4孔':'已读：表头孔口坐标','其他孔号待读':'待读：CAD名称锚点','明确标注致裂孔':'致裂孔：CAD名称锚点'}
    ax.scatter([u],[v],s=54,c=col,marker=marker,edgecolors='white',linewidths=.7,zorder=4,label=labels[cat] if cat not in shown else None)
    shown.add(cat)
    ax.annotate(name.replace('(致裂孔)',''),(u,v),xytext=offsets.get(name,(8,8)),textcoords='offset points',fontsize=9,color=col,
                bbox={'facecolor':'white','alpha':.91,'edgecolor':'none','pad':1.5},
                arrowprops={'arrowstyle':'-','color':col,'lw':.65},zorder=5)
ax.set(xlim=(-300,1950),ylim=(-450,1150),xlabel='工作面局部 u / m',ylabel='工作面局部 v / m')
ax.set_aspect('equal');ax.grid(alpha=.15)
ax.legend(loc='upper left',fontsize=9,framealpha=.95)
fig.text(.08,.10,'橙色、红色点表示文字位置，不作为钻孔孔口坐标。14个待读孔号均已找到同名DWG，内容和孔号对应仍需读取核实。',fontsize=9.5,color='#5d6870')
fig.text(.08,.065,'窗口沿用上一阶段背景范围，仅用于资料清点；不代表6306工程边界或全矿钻孔总数。致裂孔是否有可用层序需另查。',fontsize=9.5,color='#5d6870')
fig.savefig(ROOT/'6306_borehole_inventory.png');plt.close(fig)
summary={'name_count':24,'read_four':4,'additional_non_fracturing_labels':14,'explicit_fracturing_labels':6,
         'all_14_additional_same_name_dwg_present':True,'geological_hole_type_and_depths_not_yet_verified':True,
         'lookup_extent_uv_m':ext['extent_uv_m'],'scope':'当前背景窗口；非最终研究域；非全矿总量',
         'source_plan_sha256':reg['original_dxf_sha256'],
         'input_hashes':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inp.iterdir() if p.is_file()}}
(ROOT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in summary.items() if k!='input_hashes'},ensure_ascii=False,indent=2))
