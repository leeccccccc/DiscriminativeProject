"""Lecture-style inference: custom YOLOv8 -> IDs, confidence, pixel boxes."""
from pathlib import Path
import argparse, json, copy
import torch
from ultralytics import YOLO

ROOT=Path(__file__).resolve().parent

def detect(image, weights=None, conf=0.25):
    if weights is None:
        record=json.loads((ROOT/'trained_run.json').read_text())
        if record.get('revision')!='mixed_layout_v1':raise RuntimeError('Train the mixed-layout model first')
        run=ROOT/record['run']
        weights=run/'weights/best.pt'
    model=YOLO(str(weights))
    result=model(str(image),imgsz=640,conf=conf,iou=0.7,
                 device='cuda' if torch.cuda.is_available() else 'cpu')[0]
    rows=[]
    for box in result.boxes:
        cls=int(box.cls.item())
        row={'class_index':cls,'object_id':result.names[cls].split()[0],
             'name':result.names[cls].split(' ',1)[1],
             'confidence':float(box.conf.item()),
             'xyxy':[round(float(v),1) for v in box.xyxy[0].cpu().tolist()]}
        rows.append(row)
        print(f"{row['object_id']} {row['name']}  confidence={row['confidence']:.3f}  xyxy={row['xyxy']}")
    out=ROOT/'predictions';out.mkdir(exist_ok=True)
    stem=Path(image).stem
    display_result=copy.copy(result)
    display_result.names={k:v.split()[0] for k,v in result.names.items()}
    display_result.save(filename=str(out/f'{stem}_detected.jpg'))
    (out/f'{stem}_detected.json').write_text(json.dumps(rows,indent=2))
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('image');p.add_argument('--weights');p.add_argument('--conf',type=float,default=.25)
    args=p.parse_args();detect(args.image,args.weights,args.conf)
