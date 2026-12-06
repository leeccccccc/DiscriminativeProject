"""Generate auditable object-box proposals locally with Grounding DINO.

Class IDs come from folders, never from the teacher's predicted labels.
One highest-scoring target proposal per supplied single-target source image.
Manual visual corrections are applied separately from annotation_overrides.json.
"""
from pathlib import Path
import os, json, argparse, time
ROOT = Path(__file__).resolve().parent
os.environ.setdefault('HF_HOME', str(ROOT / '.cache/huggingface'))
os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
import torch
from PIL import Image, ImageDraw
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from prepare_dataset import CLASSES

PROMPTS = ['a globe.', 'a water bottle.', 'a toilet paper roll. a tissue roll.',
           'a stop sign.', 'a dog.', 'a car. a truck.', 'a coffee mug.',
           'a giraffe figurine.', 'a yellow rabbit toy.', 'a dragon figurine.',
           'a cat plush toy.', 'a shoe.', 'eyeglasses.', 'a cinnamoroll toy. a lamp.',
           'a banana.', 'a jar.', 'a toothpaste tube.', 'a teapot.', 'a wine bottle.', 'a cat.']

def main(limit=0):
    output = ROOT/'source_annotations.json'
    annotations = json.loads(output.read_text()) if output.exists() else {}
    model_id = 'IDEA-Research/grounding-dino-tiny'
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to('cuda').eval()
    torch.set_num_threads(4)
    started=time.time()
    for cls,(obj,name) in enumerate(CLASSES):
        files=sorted((ROOT.parent/'images'/('images_'+obj)).glob('*.jpg'))
        if limit: files=files[:limit]
        for p in files:
            key=p.relative_to(ROOT.parent).as_posix()
            if key in annotations: continue
            im=Image.open(p).convert('RGB')
            inputs=processor(images=im,text=PROMPTS[cls],return_tensors='pt',
                             size={'shortest_edge':480,'longest_edge':800}).to('cuda')
            with torch.inference_mode(): result=model(**inputs)
            found=processor.post_process_grounded_object_detection(result,inputs.input_ids,
                         threshold=0.05,text_threshold=0.2,target_sizes=[(im.height,im.width)])[0]
            candidates=[]
            for b,s in zip(found['boxes'].cpu().tolist(),found['scores'].cpu().tolist()):
                b=[max(0,min(im.width,b[0])),max(0,min(im.height,b[1])),
                   max(0,min(im.width,b[2])),max(0,min(im.height,b[3]))]
                if b[2]-b[0]>4 and b[3]-b[1]>4:
                    candidates.append({'xyxy':[round(x,2) for x in b],'score':round(s,4)})
            candidates.sort(key=lambda x:-x['score'])
            annotations[key]={'class_index':cls,'object_id':obj,'prompt':PROMPTS[cls],
                              'teacher':model_id,'candidates':candidates[:5],
                              'xyxy':candidates[0]['xyxy'] if candidates else None,
                              'score':candidates[0]['score'] if candidates else 0,
                              'review':'automatic proposal'}
            if len(annotations)%20==0:
                output.write_text(json.dumps(annotations,indent=2))
                print(f'{len(annotations)} images; {time.time()-started:.0f}s',flush=True)
        output.write_text(json.dumps(annotations,indent=2))
        print(obj,'done',flush=True)
    make_sheets(annotations)

def make_sheets(annotations=None):
    annotations=annotations or json.loads((ROOT/'source_annotations.json').read_text())
    dest=ROOT/'annotation_review'; dest.mkdir(exist_ok=True)
    for cls,(obj,name) in enumerate(CLASSES):
        rows=[(k,v) for k,v in annotations.items() if v['class_index']==cls]
        # 25 readable images per page; index refers to the sorted source list.
        for page in range((len(rows)+24)//25):
            board=Image.new('RGB',(1120,1240),'white'); d=ImageDraw.Draw(board)
            for j,(key,r) in enumerate(rows[page*25:(page+1)*25]):
                im=Image.open(ROOT.parent/key).convert('RGB'); draw=ImageDraw.Draw(im)
                if r['xyxy']: draw.rectangle(r['xyxy'],outline='red',width=2)
                x=j%5*224;y=j//5*248;board.paste(im,(x,y))
                d.text((x+2,y+225),f'{page*25+j:03d} {obj} {r["score"]:.2f}',fill='black')
            board.save(dest/f'{obj}_{page}.jpg')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--limit',type=int,default=0);p.add_argument('--sheets',action='store_true');a=p.parse_args()
    make_sheets() if a.sheets else main(a.limit)
