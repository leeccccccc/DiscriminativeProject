"""Validate the saved dataset independently of the generator."""
import json
import re
from collections import Counter
from pathlib import Path
from PIL import Image

ROOT=Path(__file__).resolve().parent

def verify():
    splits=json.loads((ROOT/'source_splits.json').read_text(encoding='utf-8'))
    manifest=json.loads((ROOT/'dataset/manifest.json').read_text(encoding='utf-8'))
    hashes={s:{r['sha256'] for rows in classes.values() for r in rows} for s,classes in splits.items()}
    for a,b in [('train','val'),('train','test'),('val','test')]:
        assert not hashes[a]&hashes[b], (a,b,'source leakage')
    groups={s:{re.search(r'_src(\d+)_',r['path']).group(1) for r in classes['2']} for s,classes in splits.items()}
    for a,b in [('train','val'),('train','test'),('val','test')]:
        assert not groups[a]&groups[b], (a,b,'OBJ002 original-source leakage')
    assert [len(groups[s]) for s in ('train','val','test')]==[6,2,2]
    report={}
    for s,n in [('train',400),('val',100),('test',100)]:
        images=sorted((ROOT/'dataset/images'/s).glob('*.jpg'))
        labels=sorted((ROOT/'dataset/labels'/s).glob('*.txt'))
        assert len(images)==len(labels)==len(manifest[s])==n
        assert {p.stem for p in images}=={p.stem for p in labels}
        counts=Counter(); used=set(); compositions=set();layouts=Counter();total=0
        source_records={r['path']:r for rows in splits[s].values() for r in rows}
        for record,p in zip(manifest[s],labels):
            assert Path(record['image']).stem==p.stem
            im=Image.open(ROOT/'dataset'/record['image']); assert im.size==(640,640)
            rows=[list(map(float,row.split())) for row in p.read_text().splitlines()]
            layout=record['layout'];layouts[layout]+=1
            expected={'grid_2x2':4,'grid_2x3':6,'grid_3x3':9}
            assert len(rows)==len(record['objects']) and 3<=len(rows)<=9
            if layout in expected:assert len(rows)==expected[layout]
            total+=len(rows)
            classes=set()
            for row,obj in zip(rows,record['objects']):
                cls,cx,cy,w,h=row
                assert cls==int(cls) and 0<=cls<20 and cls==obj['class_index']
                assert -1e-6<=cx-w/2<cx+w/2<=1+1e-6 and -1e-6<=cy-h/2<cy+h/2<=1+1e-6
                reconstructed=[(cx-w/2)*640,(cy-h/2)*640,(cx+w/2)*640,(cy+h/2)*640]
                assert all(abs(a-b)<.001 for a,b in zip(reconstructed,obj['xyxy']))
                assert obj['sha256'] in hashes[s]
                src=source_records[obj['source']]
                assert obj['sha256']==src['sha256'] and obj['source_xyxy']==src['source_xyxy']
                x,y,x2,y2=obj['tile_xyxy'];assert 0<=x<x2<=640 and 0<=y<y2<=640 and x2-x==y2-y
                scale=(x2-x)/224;assert abs(scale-obj['scale'])<1e-9
                a,b,c,d=src['source_xyxy']
                assert all(abs(v-z)<1e-6 for v,z in zip(obj['xyxy'],[x+a*scale,y+b*scale,x+c*scale,y+d*scale]))
                counts[int(cls)]+=1; classes.add(cls); used.add(obj['sha256'])
            assert len(classes)==len(rows)
            patches=[o['tile_xyxy'] for o in record['objects']]
            for i,a in enumerate(patches):
                for b in patches[:i]:
                    assert min(a[2],b[2])<=max(a[0],b[0]) or min(a[3],b[3])<=max(a[1],b[1]), 'Occluding patches'
            key=tuple(o['sha256'] for o in record['objects']); assert key not in compositions
            compositions.add(key)
        assert layouts=={'grid_2x2':n//5,'grid_2x3':n*15//100,'grid_3x3':n*15//100,'random':n//2}
        assert len(counts)==20 and max(counts.values())-min(counts.values())<=1
        report[s]={'composites':n,'boxes':total,'boxes_per_class_range':[min(counts.values()),max(counts.values())],
                   'layouts':dict(layouts),
                   'source_pool_size':len(hashes[s]),'unique_sources_used':len(used)}
    report['source_hash_overlap']=0
    report['patch_overlap']=0
    report['box_transform_verified']=True
    report['OBJ002_group_overlap']=0
    report['OBJ002_source_groups']={s:sorted(g) for s,g in groups.items()}
    import yaml
    for layout in ('grid_2x2','grid_2x3','grid_3x3','random'):
        listed=(ROOT/'dataset'/f'test_{layout}.txt').read_text().splitlines()
        expected=['./'+r['image'] for r in manifest['test'] if r['layout']==layout]
        assert listed==expected, (layout,'subset mismatch')
        cfg=yaml.safe_load((ROOT/'dataset'/f'data_{layout}.yaml').read_text())
        assert cfg['test']==f'test_{layout}.txt'
    report['layout_subsets_verified']=True
    (ROOT/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    return report

if __name__=='__main__': verify()
