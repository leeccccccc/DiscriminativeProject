"""Generate the assignment report from actual saved training results."""
from pathlib import Path
import json
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
ROOT=Path(__file__).resolve().parent

def main():
    metrics=json.loads((ROOT/'metrics.json').read_text())
    summary=json.loads((ROOT/'dataset_summary.json').read_text())
    diagnostic=json.loads((ROOT/'detection_summary.json').read_text())
    layout_metrics=json.loads((ROOT/'layout_metrics.json').read_text())
    run=ROOT/json.loads((ROOT/'trained_run.json').read_text())['run']
    import pandas as pd
    history=pd.read_csv(run/'results.csv');history.columns=history.columns.str.strip()
    out=ROOT/'output/pdf';out.mkdir(parents=True,exist_ok=True)
    styles=getSampleStyleSheet();styles['BodyText'].fontSize=10;styles['BodyText'].leading=14
    story=[]
    def p(text,style='BodyText'):story.append(Paragraph(text,styles[style]));story.append(Spacer(1,8))
    def table(rows,widths=None):
        t=Table(rows,colWidths=widths,hAlign='LEFT');t.setStyle(TableStyle([
            ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#18344e')),('TEXTCOLOR',(0,0),(-1,0),colors.white),
            ('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTSIZE',(0,0),(-1,-1),9),
            ('BOTTOMPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),7),
            ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#eef3f7'),colors.white]),
            ('VALIGN',(0,0),(-1,-1),'TOP')]));story.append(t);story.append(Spacer(1,12))
    p('MILESTONE #2','Title');p('Custom YOLOv8 multi-object detection','Heading2')
    p('IE7615 - Mixed grids and random placement - 20 object IDs')
    p('Task and delivered result','Heading2')
    p('Randomly concatenate single-object photographs, fine-tune YOLOv8, and return object IDs and pixel locations for a new composite. The deliverables include an executed notebook, trained best.pt checkpoint, dataset, inference script, quantitative evaluation, and 100 test composites in a sharing ZIP.')
    table([['Requirement','Implementation'],['At least 100 multi-object images','600 composites: 400 train / 100 val / 100 test'],['Custom YOLOv8 training','COCO-pretrained YOLOv8n, 20 output classes'],['IDs and locations','OBJ ID, name, confidence and (x1,y1,x2,y2)']],[155,345])
    p('What follows the classroom demo','Heading2')
    p('The notebook retains the Lecture 3 sequence and Ultralytics calls: YOLO("yolov8n.pt"), model.train(...), model.val(...), reloading weights/best.pt, result.plot(), and iterating result.boxes. The only substantial addition is preparing the assignment-specific concatenated dataset and object annotations. The lecture provides its own pre-labeled datasets; our source images do not.')
    p('Model and training','Heading2')
    p(f'YOLOv8n uses a convolutional backbone, multi-scale feature fusion and an anchor-free detection head. COCO pretrained weights from the lecture folder initialize the network; Ultralytics adapts the head from 80 to 20 classes. Training uses 640 x 640 inputs, batch 16, maximum 50 epochs, patience 15, seed 7615 and NVIDIA RTX 5060. The actual run completed {len(history)} epochs. Standard Ultralytics augmentation is retained. The best checkpoint is selected by validation performance, not test performance.')
    p('Compared with the lecture\'s short demonstration (5 epochs, 320 pixels), the longer run and 640-pixel input support the smaller targets and 20 classes in this assignment. This revision starts again from the lecture COCO checkpoint; it does not continue training the earlier 2 x 2 model.')
    story.append(PageBreak())
    p('Dataset and annotation method','Title')
    p(f'The source folders contain {summary["original_images"]:,} JPG files. Byte-identical duplicates are excluded from sampling. Sources are split before composing images (approximately 70/15/15 per class). OBJ002 has pre-existing augmented variants; its ten srcXX groups are split 6/2/2 with no group overlap. Hash overlap across splits is zero.')
    p('All canvases are 640 x 640. Every split has the same layout proportions, shown below. Each image uses distinct classes. Least-used classes are randomly selected to keep class counts within one instance of each other. Source photos are cycled within their own split; reused photos are not independent captures.')
    table([['Layout','Targets/image','Train','Val','Test'],['2 x 2 grid','4','80','20','20'],['2 x 3 grid','6','60','15','15'],['3 x 3 grid','9','60','15','15'],['Random placement','3-9','200','50','50']],[135,125,80,80,80])
    p('Source patches retain their aspect ratio. Grids center square patches in their cells; random placement varies patch size and position on a neutral gray background. Rejection sampling enforces no overlap, reducing patch sizes on failed packing. There is no occlusion or grid fallback.')
    p('Object boxes, not tile boxes','Heading2')
    p('Grounding DINO tiny runs locally with the known class description to propose an object box for each source image. The highest-scoring target proposal is retained; folder IDs supply the class label. All test-source proposals and flagged low-confidence or near-full-image proposals were visually inspected before training. Corrections are preserved in annotation_overrides.json. This is assisted automatic labeling, not exhaustive independent human annotation; remaining errors can affect the reported scores.')
    p('For source box (a,b,c,d), resize scale s and paste origin (x,y), the new box is (s*a+x,s*b+y,s*c+x,s*d+y). YOLO centers and dimensions are normalized by 640. The verifier checks this transform, source isolation, per-layout counts, bounds and zero patch overlap.')
    story.append(PageBreak())
    p('Testing and evaluation','Title')
    p('As in the demo, validation and test are evaluated with model.val(). mAP uses conf=0.001; inference uses the preselected conf=0.25 and class-aware NMS IoU=0.7. Test images are not used for training, early stopping, threshold tuning or checkpoint selection.')
    table([['Split','Precision','Recall','mAP50','mAP50-95']]+[[s]+[f'{metrics[s][k]:.4f}' for k in ['precision','recall','mAP50','mAP50-95']] for s in ['val','test']],[80,105,105,105,105])
    p('mAP50 tests box overlap at IoU 0.5; mAP50-95 averages stricter overlap thresholds from 0.5 to 0.95. The reference labels are reviewed automatic boxes, so these metrics measure agreement with that annotation process.')
    p(f'The test set contains {diagnostic["total_objects"]} annotated objects. At confidence 0.25 and class-aware IoU matching at 0.5: {diagnostic["true_positives"]} correct detections, {diagnostic["false_positives"]} extra/wrong detections, and {diagnostic["false_negatives"]} missed objects. All annotated targets were correct with no extras in {diagnostic["perfect_images"]}/100 test composites. Matching is one-to-one, highest-confidence first.')
    story.append(Image(str(run/'results.png'),width=500,height=250))
    p('Saved training losses and validation metrics from this actual run.')
    story.append(PageBreak())
    p('Layout-specific evaluation','Title')
    p('These are predefined strata of the same held-out test set. Small subsets have higher uncertainty; they are descriptive results, not a basis for checkpoint or threshold selection. Per-layout mAP values should not be averaged to reconstruct overall mAP.')
    table([['Test layout','Images','Objects','mAP50','mAP50-95']]+[[k,str(diagnostic['by_layout'][k]['images']),str(diagnostic['by_layout'][k]['objects']),f'{v["mAP50"]:.4f}',f'{v["mAP50-95"]:.4f}'] for k,v in layout_metrics.items()],[130,75,85,105,105])
    table([['Test layout','Correct','Extra/wrong','Missed','Perfect images']]+[[k,str(v['tp']),str(v['fp']),str(v['fn']),f'{v["perfect_images"]}/{v["images"]}'] for k,v in diagnostic['by_layout'].items()],[130,75,100,75,120])
    story.append(Image(str(ROOT/'ground_truth_examples.jpg'),width=400,height=210))
    p('Reference boxes: first two training examples of each layout, selected before model fitting. Random placement keeps entire source-photo patches, including their backgrounds; it is not object cutout compositing.')
    p('Limitations','Heading2')
    p('Automatic labels and related source photographs can bias scores. Background cues remain, and shrinking patches can make small targets difficult. Overlapping objects and natural multi-object scenes are not evaluated. Earlier 2 x 2 results are archived, but changed test compositions and resolution prevent a controlled improvement claim. No thresholds were adjusted using these test results.')
    story.append(PageBreak())
    p('Inference and reproducibility','Title')
    story.append(Image(str(ROOT/'prediction_examples.jpg'),width=500,height=262.5))
    p('First two test examples of each layout with predicted IDs, confidence scores and object boxes. Selection is by filename within layout, not detection success. JSON and CSV retain all returned detections, including errors.')
    p('Run from the project directory','Heading2')
    p('1. Open Milestone2_YOLO_Quick_Demo.ipynb with the project .venv Python kernel. Run all cells to reuse the saved checkpoint and inspect the workflow; set RETRAIN=True to train a new run.<br/>2. For a separate image: .venv/Scripts/python.exe detect.py path/to/image.jpg<br/>3. Read the resulting annotated JPEG and JSON in predictions/. Pixel coordinates start at the image top-left; x points right and y points down.')
    p('The checked-in source annotations allow dataset regeneration without rerunning the annotation teacher. Model inference needs only Ultralytics, the trained checkpoint and the input image. README.md documents environment installation and portable paths; trained_run.json records the actual run. submission_100.zip contains the 100 held-out images and YOLO labels; they must not be reused to train this reported model.')
    p('Sources and attribution','Heading2')
    p('Lecture 3: supplied YOLO - Quick Demo.ipynb, sections 2-3 (training, evaluation and prediction). Dataset splitting/composition helper adapted from the existing sibling milestone2 project and changed to object-box coordinate transforms.<br/>Ultralytics YOLOv8: https://docs.ultralytics.com/models/yolov8/<br/>Grounding DINO API: https://huggingface.co/docs/transformers/model_doc/grounding-dino<br/>Teacher checkpoint: IDEA-Research/grounding-dino-tiny. The teacher prepares labels only and is not part of the deployed detector.')
    def footer(canvas,doc):
        canvas.setFont('Helvetica',8);canvas.setFillColor(colors.HexColor('#536575'))
        canvas.drawString(48,25,'IE7615 | Milestone 2 | Object bounding boxes')
        canvas.drawRightString(548,25,str(doc.page))
    SimpleDocTemplate(str(out/'Milestone2_Report.pdf'),pagesize=(596,842),rightMargin=48,leftMargin=48,topMargin=42,bottomMargin=45).build(story,onFirstPage=footer,onLaterPages=footer)

if __name__=='__main__':main()
