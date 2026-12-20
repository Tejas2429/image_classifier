import streamlit as st
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
from detect import MODELS, detect_with_timing
from predict import predict
from tempfile import NamedTemporaryFile

st.set_page_config(page_title='Image explorer',page_icon='🔎',layout='wide')
st.title('Image classification and object detection')
st.write('Compare pretrained detectors on the same image. All models run locally.')
st.caption('YOLO26n is optional and requires an additional dependency; review its license before distribution.')
model_ids=list(MODELS)
selected=st.multiselect('Choose detectors',model_ids,default=['fasterrcnn_320'],format_func=lambda k: MODELS[k]['name'])
threshold=st.slider('Minimum confidence',0.05,0.95,0.35,0.05,help='A lower threshold may find more objects but also increase false detections.')
image=st.file_uploader('Upload an image',type=['png','jpg','jpeg'])
sample_path=Path('runs/bus.jpg') if Path('runs/bus.jpg').is_file() else Path('runs/cpu_experiment/sample.png')
if sample_path.is_file() and st.button('Try the sample image'): st.session_state['use_sample'] = True
use_sample=st.session_state.get('use_sample', False) and sample_path.is_file()
if image or use_sample:
    source=image if image else str(sample_path)
    try: picture=ImageOps.exif_transpose(Image.open(source)).convert('RGB')
    except (UnidentifiedImageError,OSError) as exc:
        st.error(f'Unable to open this image: {exc}'); st.stop()
    if not selected: st.info('Select at least one detector.'); st.stop()
    if len(selected)>1: st.info('Comparison uses the same image and confidence threshold. Inference includes preprocessing and model processing. YOLO also includes its predictor postprocessing; model loading and drawing are excluded. CPU timings vary.')
    columns=st.columns(len(selected))
    for col, model_id in zip(columns,selected):
        with col:
            st.subheader(MODELS[model_id]['name']); st.caption(MODELS[model_id]['description'])
            with st.spinner('Loading and detecting objects...'):
                try: result=detect_with_timing(picture,threshold,model_id)
                except Exception as exc:
                    st.error(f'Detector could not run: {exc}'); continue
            detections=result['detections']; annotated=picture.copy(); draw=ImageDraw.Draw(annotated)
            for item in detections:
                draw.rectangle(item['box'],outline='red',width=max(2,picture.width//200))
                draw.text((item['box'][0]+3,item['box'][1]+3),f"{item['label']} {item['score']:.0%}",fill='red',stroke_width=1,stroke_fill='white')
            st.image(annotated,caption='Detected objects',use_column_width=True)
            st.caption(f"Inference: {result['inference_seconds']:.2f} s · Model loading/cache lookup: {result['load_seconds']:.2f} s")
            if detections:
                for item in detections: st.write(f"{item['label']}: {item['score']:.1%}")
            else: st.warning('No supported object exceeded the selected threshold.')
    st.caption('Scores are not guarantees. These models detect COCO categories and may miss or misidentify objects. Timing alone does not measure accuracy.')
    with st.expander('Experimental CIFAR-10 classifier'):
        st.caption('This separate model only knows ten categories and cannot identify people.')
        checkpoint='runs/default/best.pt' if Path('runs/default/best.pt').is_file() else 'runs/cpu_experiment/best.pt'
        if st.button('Run CIFAR-10 classifier'):
            if not Path(checkpoint).is_file(): st.warning('Train a CIFAR-10 model first.')
            else:
                with NamedTemporaryFile(suffix='.png',delete=False) as f:
                    picture.save(f,format='PNG'); path=f.name
                try:
                    for result in predict(path,checkpoint): st.write(f"{result['class']}: {result['probability']:.1%}")
                finally: Path(path).unlink(missing_ok=True)
