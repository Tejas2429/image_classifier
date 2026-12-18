import streamlit as st
from pathlib import Path
from PIL import Image, ImageDraw
from detect import detect
from predict import predict
from tempfile import NamedTemporaryFile

st.set_page_config(page_title='Image explorer',page_icon='🔎')
st.title('Image classification explorer')
st.write('Detect people and common objects in an image.')
st.caption('The detector uses a pretrained COCO model. Predictions can be wrong or missed.')
image=st.file_uploader('Upload an image',type=['png','jpg','jpeg'])
sample_path=Path('runs/cpu_experiment/sample.png')
use_sample=st.button('Try the sample image') if sample_path.is_file() else False
if image or use_sample:
    source=image if image else str(sample_path)
    picture=Image.open(source).convert('RGB')
    with st.spinner('Finding objects... The model may take a moment on CPU.'):
        try: detections=detect(picture)
        except Exception as exc:
            st.error(f'Could not load or run the object detector: {exc}')
            st.stop()
    annotated=picture.copy(); draw=ImageDraw.Draw(annotated)
    for item in detections:
        draw.rectangle(item['box'],outline='red',width=max(2, picture.width//200))
        draw.text((item['box'][0]+3,item['box'][1]+3),f"{item['label']} {item['score']:.0%}",fill='red',stroke_width=1,stroke_fill='white')
    st.image(annotated,caption='Detected objects',width=450)
    if detections:
        st.subheader('Detected')
        for item in detections: st.write(f"{item['label']}: {item['score']:.1%}")
    else: st.warning('No supported object was detected with enough confidence. Try a clearer image; the object may also be outside the detector’s categories.')
    with st.expander('Experimental CIFAR-10 classifier'):
        st.caption('This older model only knows ten categories and cannot identify people. Its scores are meaningful only for images from those categories.')
        checkpoint='runs/default/best.pt' if Path('runs/default/best.pt').is_file() else 'runs/cpu_experiment/best.pt'
        if st.button('Run CIFAR-10 classifier'):
            if not Path(checkpoint).is_file(): st.warning('Train a CIFAR-10 model first.')
            else:
                with NamedTemporaryFile(suffix='.png',delete=False) as f:
                    picture.save(f,format='PNG'); path=f.name
                try:
                    for result in predict(path,checkpoint): st.write(f"{result['class']}: {result['probability']:.1%}")
                finally: Path(path).unlink(missing_ok=True)
