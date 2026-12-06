"""Create auditable review sheets, prioritizing all held-out source images."""
from pathlib import Path
import json
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parent

def main():
    ann=json.loads((ROOT/'source_annotations.json').read_text())
    splits=json.loads((ROOT/'source_splits.json').read_text())
    groups={f'test_{int(c):02d}':[r['path'] for r in rows] for c,rows in splits['test'].items()}
    groups['flagged']=[k for k,v in ann.items() if v['score']<.35 or v['xyxy'] is None
        or (v['xyxy'][2]-v['xyxy'][0])*(v['xyxy'][3]-v['xyxy'][1])>224*224*.92]
    dest=ROOT/'review_priority';dest.mkdir(exist_ok=True)
    index={}
    for name,keys in groups.items():
        keys=sorted(keys)
        index[name]=keys
        for page in range((len(keys)+19)//20):
            canvas=Image.new('RGB',(1120,1000),'white');d=ImageDraw.Draw(canvas)
            for j,k in enumerate(keys[page*20:(page+1)*20]):
                v=ann[k];im=Image.open(ROOT.parent/k).convert('RGB')
                if v['xyxy']: ImageDraw.Draw(im).rectangle(v['xyxy'],outline='red',width=2)
                x=j%5*224;y=j//5*250;canvas.paste(im,(x,y))
                d.text((x+2,y+225),f'{page*20+j:02d} {v["object_id"]} {v["score"]:.2f}',fill='black')
            canvas.save(dest/f'{name}_{page}.jpg')
    (dest/'index.json').write_text(json.dumps(index,indent=2))
    print({k:len(v) for k,v in groups.items()})

if __name__=='__main__':main()
