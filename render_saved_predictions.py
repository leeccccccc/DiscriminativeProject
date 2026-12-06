"""Render existing predictions with compact IDs, without running inference again."""
from pathlib import Path
import json
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parent

def main():
    rows=json.loads((ROOT/'test_predictions.json').read_text())
    size=640
    manifest=json.loads((ROOT/'dataset/manifest.json').read_text())['test']
    names=[Path(r['image']).name for layout in ['grid_2x2','grid_2x3','grid_3x3','random']
           for r in [q for q in manifest if q['layout']==layout][:2]]
    by_name={r['image']:r for r in rows}
    board=Image.new('RGB',(size*4,(size+32)*2),'white');d=ImageDraw.Draw(board)
    font=ImageFont.truetype('arial.ttf',16)
    colors=['#0089ee','#dd2233','#8b35cc','#008852','#c27400']
    for i,name in enumerate(names):
        r=by_name[name]
        im=Image.open(ROOT/'dataset/images/test'/r['image']).convert('RGB');draw=ImageDraw.Draw(im)
        occupied=[]
        for obj in r['detections']:
            x1,y1,x2,y2=obj['xyxy'];color=colors[obj['class_index']%len(colors)]
            draw.rectangle([x1,y1,x2,y2],outline=color,width=2)
            label=f'{obj["object_id"]} {obj["confidence"]:.2f}'
            w=draw.textbbox((0,0),label,font=font)[2]+8;h=22
            x=max(0,min(x1,size-w));y=max(0,y1-h)
            while any(x<b[2] and x+w>b[0] and y<b[3] and y+h>b[1] for b in occupied) and y+2*h<size:y+=h
            occupied.append([x,y,x+w,y+h])
            draw.rectangle([x,y,x+w,y+h],fill=color);draw.text((x+4,y+2),label,font=font,fill='white')
        im.save(ROOT/'predictions'/r['image'])
        x=i%4*size;y=i//4*(size+32);board.paste(im,(x,y));d.text((x+8,y+size+5),r['layout']+' '+r['image'],font=font,fill='black')
    board.save(ROOT/'prediction_examples.jpg',quality=95)

if __name__=='__main__':main()
