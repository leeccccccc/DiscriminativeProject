"""One-to-one class-aware detection matching at the deployment threshold."""
from pathlib import Path
import json, csv
ROOT=Path(__file__).resolve().parent

def iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return inter/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)

def main():
    pred=json.loads((ROOT/'test_predictions.json').read_text())
    manifest=json.loads((ROOT/'dataset/manifest.json').read_text())['test']
    truth={Path(r['image']).name:r['objects'] for r in manifest}
    layouts={Path(r['image']).name:r['layout'] for r in manifest}
    stats=[]; exported=[]
    for row in pred:
        gt=truth[row['image']]; used=set();hits=0
        for p in sorted(row['detections'],key=lambda x:-x['confidence']):
            candidates=[(iou(p['xyxy'],g['xyxy']),i) for i,g in enumerate(gt)
                        if i not in used and g['class_index']==p['class_index']]
            overlap,j=max(candidates,default=(0,-1))
            if overlap>=.5:used.add(j);hits+=1
            exported.append({'image':row['image'],'object_id':p['object_id'],'class_index':p['class_index'],
                'confidence':p['confidence'],**dict(zip(['x1','y1','x2','y2'],p['xyxy']))})
        stats.append({'image':row['image'],'layout':layouts[row['image']],'targets':len(gt),'tp':hits,'fp':len(row['detections'])-hits,'fn':len(gt)-hits})
    tp=sum(r['tp'] for r in stats);fp=sum(r['fp'] for r in stats);fn=sum(r['fn'] for r in stats)
    summary={'confidence':.25,'nms_iou':.7,'matching_iou':.5,'true_positives':tp,'false_positives':fp,
        'false_negatives':fn,'precision':tp/(tp+fp) if tp+fp else 0,'recall':tp/(tp+fn),
        'perfect_images':sum(r['fp']==r['fn']==0 for r in stats),'images':len(stats),'per_image':stats}
    summary['total_objects']=tp+fn
    summary['by_layout']={}
    for layout in sorted(set(layouts.values())):
        group=[r for r in stats if r['layout']==layout]
        a,b,c=[sum(r[k] for r in group) for k in ['tp','fp','fn']]
        summary['by_layout'][layout]={'images':len(group),'objects':a+c,'tp':a,'fp':b,'fn':c,
            'precision':a/(a+b) if a+b else 0,'recall':a/(a+c),
            'perfect_images':sum(r['fp']==r['fn']==0 for r in group)}
    (ROOT/'detection_summary.json').write_text(json.dumps(summary,indent=2))
    with (ROOT/'test_predictions.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['image','object_id','class_index','confidence','x1','y1','x2','y2']);w.writeheader();w.writerows(exported)
    print(json.dumps({k:v for k,v in summary.items() if k!='per_image'},indent=2))
    return summary

if __name__=='__main__':main()
