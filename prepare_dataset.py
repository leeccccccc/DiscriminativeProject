"""Dataset preparation adapted from the sibling milestone2 project.
Training/inference follow Lecture 3 in Milestone2_YOLO_Quick_Demo.ipynb.
Annotations are object-box proposals with documented visual corrections.
"""
from pathlib import Path
import argparse
import hashlib
import json
import random
import re
import shutil
import zipfile
from collections import Counter
import math

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'images'
SEED = 7615
SIZE = 640
REVISION = 'mixed_layout_v1'
LAYOUTS = {'grid_2x2': (2,2), 'grid_2x3': (2,3), 'grid_3x3': (3,3), 'random': None}

def placement(layout, count, rng):
    """Aspect-preserving square source patches; random patches never overlap."""
    if layout != 'random':
        rows,cols=LAYOUTS[layout]
        side=min(SIZE//rows,SIZE//cols)
        return [(int((c+.5)*SIZE/cols-side/2),int((r+.5)*SIZE/rows-side/2),side)
                for r in range(rows) for c in range(cols)]
    # Restart and gradually reduce the allowed size if rejection sampling packs poorly.
    for attempt in range(80):
        upper=max(135,int(min(260,SIZE/math.sqrt(count)*.88)*(0.985**attempt)))
        sizes=sorted([rng.randint(120,upper) for _ in range(count)],reverse=True)
        placed=[]
        for side in sizes:
            for _ in range(600):
                x=rng.randint(0,SIZE-side);y=rng.randint(0,SIZE-side)
                if all(x+side+4<=a or a+s+4<=x or y+side+4<=b or b+s+4<=y for a,b,s in placed):
                    placed.append((x,y,side));break
            else:break
        if len(placed)==count:
            rng.shuffle(placed)
            return placed
    raise RuntimeError('Non-overlapping random packing failed')
CLASSES = [('OBJ000','Globe'),('OBJ001','Water Bottle'),('OBJ002','tissue'),
 ('OBJ004','Stop Sign'),('OBJ006','dog'),('OBJ007','Car'),('OBJ011','coffee mug'),
 ('OBJ070','Giraffe figurine'),('OBJ108','Usagi Toy'),('OBJ111','Dragon'),
 ('OBJ123','Cat plush'),('OBJ125','Shoe'),('OBJ201','Glasses'),
 ('OBJ222','Cinnamoroll Lamp'),('OBJ523','banana'),('OBJ529','garlic jar'),
 ('OBJ608','toothpaste'),('OBJ666','Turkish teapot'),('OBJ777','Porto Wine'),
 ('OBJ916','Siberian Cat')]

def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')

def prepare():
    from PIL import Image, ImageDraw
    import yaml
    rng = random.Random(SEED)
    annotations = json.loads((ROOT/'source_annotations.json').read_text())
    override_path = ROOT/'annotation_overrides.json'
    overrides = json.loads(override_path.read_text()) if override_path.exists() else {}
    splits = {s:{} for s in ('train','val','test')}
    seen, duplicates, inventory = {}, [], []
    for index,(obj,name) in enumerate(CLASSES):
        unique=[]
        files=sorted((SOURCE / ('images_'+obj)).glob('*.jpg'))
        for p in files:
            key = p.relative_to(ROOT.parent).as_posix()
            annotation = overrides.get(key, annotations[key])
            if annotation.get('xyxy') is None and not annotation.get('exclude'):
                continue
            with Image.open(p) as im:
                assert im.size == (224,224), (p,im.size)
                im.verify()
            digest=hashlib.sha256(p.read_bytes()).hexdigest()
            if digest in seen:
                assert seen[digest]['obj']==obj, 'Duplicate assigned to different classes'
                duplicates.append({'removed':str(p.relative_to(ROOT.parent)), 'kept':seen[digest]['path']})
                continue
            record={'path':key,'sha256':digest,'obj':obj,'source_xyxy':annotation.get('xyxy',annotations[key]['xyxy'])}
            seen[digest]=record
            unique.append(record)
        rng.shuffle(unique)
        n=len(unique); a=int(.70*n); b=int(.15*n)
        partitions=(unique[:a],unique[a:a+b],unique[a+b:])
        if obj=='OBJ002':
            # Split original captures, not their pre-existing augmented variants.
            for record in unique:
                record['source_group']=re.search(r'_src(\d+)_',record['path']).group(1)
            groups=sorted({record['source_group'] for record in unique})
            assert len(groups)==10
            random.Random(SEED).shuffle(groups)
            group_partitions=(groups[:6],groups[6:8],groups[8:])
            partitions=tuple([r for r in unique if r['source_group'] in group_set] for group_set in group_partitions)
        partitions=tuple([r for r in rows if not overrides.get(r['path'],{}).get('exclude')] for rows in partitions)
        for split,records in zip(splits,partitions):
            splits[split][str(index)]=records
        inventory.append({'class_index':index,'object_id':obj,'name':name,'original':len(files),
                          'unique':n,**{s:len(rows) for s,rows in zip(splits,partitions)}})
    hashsets=[{r['sha256'] for rows in splits[s].values() for r in rows} for s in splits]
    assert all(not hashsets[i]&hashsets[j] for i in range(3) for j in range(i))
    save_json(ROOT/'source_splits.json',splits)
    save_json(ROOT/'class_map.json',[dict(class_index=i,object_id=o,name=n) for i,(o,n) in enumerate(CLASSES)])
    manifests={}
    for split,count in [('train',400),('val',100),('test',100)]:
        image_dir=ROOT/'dataset'/'images'/split; image_dir.mkdir(parents=True,exist_ok=True)
        label_dir=ROOT/'dataset'/'labels'/split; label_dir.mkdir(parents=True,exist_ok=True)
        # Exactly 20% / 15% / 15% / 50% in EVERY split.
        schedule=['grid_2x2']*(count//5)+['grid_2x3']*(count*15//100)+['grid_3x3']*(count*15//100)+['random']*(count//2)
        rng.shuffle(schedule)
        class_counts=Counter({c:0 for c in range(20)})
        # Cycle shuffled source pools so all available photos are used before repeats.
        pools={}; positions={}
        for c in range(20):
            pools[c]=list(splits[split][str(c)]); rng.shuffle(pools[c]); positions[c]=0
        records=[]
        for number,layout in enumerate(schedule):
            n_objects=rng.randint(3,9) if layout=='random' else math.prod(LAYOUTS[layout])
            order=list(range(20));rng.shuffle(order)
            classes=sorted(order,key=lambda c:class_counts[c])[:n_objects]
            rng.shuffle(classes);class_counts.update(classes)
            patches=placement(layout,n_objects,rng)
            gray=rng.randint(35,225)
            canvas=Image.new('RGB',(SIZE,SIZE),(gray,gray,gray)); labels=[]; sources=[]
            for c,(x,y,side) in zip(classes,patches):
                pool=pools[c]; pos=positions[c]
                if pos and pos%len(pool)==0: rng.shuffle(pool)
                record=pool[pos%len(pool)]; positions[c]+=1
                with Image.open(ROOT.parent/record['path']) as im:
                    canvas.paste(im.convert('RGB').resize((side,side),Image.Resampling.LANCZOS),(x,y))
                a,b,d,e=record['source_xyxy']
                scale=side/224
                xyxy=[x+a*scale,y+b*scale,x+d*scale,y+e*scale]
                labels.append(f'{c} {(xyxy[0]+xyxy[2])/2/SIZE:.8f} {(xyxy[1]+xyxy[3])/2/SIZE:.8f} {(xyxy[2]-xyxy[0])/SIZE:.8f} {(xyxy[3]-xyxy[1])/SIZE:.8f}')
                sources.append({'class_index':c,'source':record['path'],'sha256':record['sha256'],
                                'source_xyxy':record['source_xyxy'],'scale':scale,
                                'tile_xyxy':[x,y,x+side,y+side],'xyxy':xyxy})
            stem=f'{split}_{number:04d}'
            canvas.save(image_dir/(stem+'.jpg'),quality=95)
            (label_dir/(stem+'.txt')).write_text('\n'.join(labels)+'\n',encoding='utf-8')
            records.append({'image':f'images/{split}/{stem}.jpg','layout':layout,'size':[SIZE,SIZE],'objects':sources})
        manifests[split]=records
    (ROOT/'dataset'/'data.yaml').write_text(yaml.safe_dump({'path':str((ROOT/'dataset').resolve()),
        'train':'images/train','val':'images/val','test':'images/test',
        'names':{i:f'{o} {n}' for i,(o,n) in enumerate(CLASSES)}},sort_keys=False),encoding='utf-8')
    save_json(ROOT/'dataset'/'manifest.json',manifests)
    # Subset lists let model.val report mAP by layout without copying images.
    for layout in LAYOUTS:
        items=[r['image'] for r in manifests['test'] if r['layout']==layout]
        (ROOT/'dataset'/f'test_{layout}.txt').write_text('\n'.join('./'+p for p in items)+'\n')
        cfg=yaml.safe_load((ROOT/'dataset/data.yaml').read_text())
        cfg['test']=f'test_{layout}.txt'
        (ROOT/'dataset'/f'data_{layout}.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    source_groups={s:sorted({r['source_group'] for r in splits[s]['2']}) for s in splits}
    assert all(not set(source_groups[a])&set(source_groups[b]) for a,b in [('train','val'),('train','test'),('val','test')])
    summary={'seed':SEED,'revision':REVISION,'image_size':SIZE,'OBJ002_source_groups':source_groups,
       'original_images':sum(r['original'] for r in inventory),
       'unique_images':len(seen),'duplicate_files_removed':duplicates,'classes':inventory,
       'composites':{'train':400,'val':100,'test':100},'objects_per_composite':[3,9],
       'layout_counts':{s:dict(Counter(r['layout'] for r in rows)) for s,rows in manifests.items()},
       'object_counts':{s:sum(len(r['objects']) for r in rows) for s,rows in manifests.items()},
       'class_counts':{s:dict(Counter(o['class_index'] for r in rows for o in r['objects'])) for s,rows in manifests.items()},
       'annotation_policy':'Grounding DINO object-box proposals with visual review and corrections; not exhaustive human ground truth.',
       'annotation_overrides':len(overrides),
       'excluded_sources':{k:v['reason'] for k,v in overrides.items() if v.get('exclude')},
       'split_hash_overlap':0}
    save_json(ROOT/'dataset_summary.json',summary)
    # First two examples of each layout, chosen before training.
    examples=[r for layout in LAYOUTS for r in [q for q in manifests['train'] if q['layout']==layout][:2]]
    board=Image.new('RGB',(SIZE*4,(SIZE+32)*2),'white'); draw=ImageDraw.Draw(board)
    for i,record in enumerate(examples):
        im=Image.open(ROOT/'dataset'/record['image']).convert('RGB'); d=ImageDraw.Draw(im)
        for obj in record['objects']:
            x1,y1,x2,y2=obj['xyxy']; d.rectangle((x1,y1,x2,y2),outline='lime',width=2)
            d.text((x1+7,y1+7),CLASSES[obj['class_index']][0],fill='black',stroke_width=2,stroke_fill='white')
        x=i%4*SIZE; y=i//4*(SIZE+32); board.paste(im,(x,y)); draw.text((x+8,y+SIZE+5),record['layout']+' '+Path(record['image']).name,fill='black')
    board.save(ROOT/'ground_truth_examples.jpg')
    shared=ROOT/'submission_100'
    for kind in ('images','labels'):
        (shared/kind).mkdir(parents=True,exist_ok=True)
        for p in (ROOT/'dataset'/kind/'test').iterdir():
            if p.suffix in ('.jpg','.txt'): shutil.copy2(p,shared/kind/p.name)
    shutil.copy2(ROOT/'class_map.json',shared/'class_map.json')
    save_json(shared/'layouts.json',{Path(r['image']).name:r['layout'] for r in manifests['test']})
    (shared/'README.txt').write_text('100 held-out 640x640 composites: 20 grid 2x2, 15 grid 2x3, 15 grid 3x3, 50 random.\n'
        'YOLO: class_index center_x center_y width height (normalized); object boxes from reviewed automatic proposals.\n'
        'These images are the test set and must not be used to train this model.\n',encoding='utf-8')
    with zipfile.ZipFile(ROOT/'submission_100.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in shared.rglob('*'):
            if p.is_file(): z.write(p,p.relative_to(ROOT))
    print(json.dumps({k:v for k,v in summary.items() if k!='classes'},indent=2))
    return summary

if __name__ == "__main__":
    prepare()
