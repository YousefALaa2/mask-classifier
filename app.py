import gradio as gr
import numpy as np
import tensorflow as tf
from PIL import Image

# Load model
model_save_path = 'mask_detector_model.keras'
model = tf.keras.models.load_model(model_save_path)

labels_map = {0: 'No Mask', 1: 'Mask'}

# Model expects: batch=32, 150x150, grayscale (1 channel), sigmoid output
IMG_HEIGHT = 150
IMG_WIDTH  = 150
BATCH_SIZE = 32   # fixed batch size baked into the model


def predict(image: Image.Image):
    if image is None:
        return "No image provided", ""

    # Convert to grayscale — model was trained on 1-channel images
    img = image.convert("L").resize((IMG_WIDTH, IMG_HEIGHT))
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = arr[..., np.newaxis]          # (150, 150, 1)

    # Pad to the fixed batch size the model expects
    batch = np.zeros((BATCH_SIZE, IMG_HEIGHT, IMG_WIDTH, 1), dtype=np.float32)
    batch[0] = arr

    preds = model.predict(batch, verbose=0)   # (32, 1)
    confidence = float(preds[0][0])           # sigmoid score for class 1

    class_idx = 1 if confidence >= 0.5 else 0
    display_conf = confidence if class_idx == 1 else 1.0 - confidence

    label = labels_map[class_idx]
    emoji = "😷" if class_idx == 1 else "🚫"

    return f"{emoji}  {label}", f"{display_conf * 100:.1f}%"


css = """
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@700;800&family=DM+Sans:wght@400;500&display=swap');
body, .gradio-container { font-family: 'DM Sans', sans-serif !important; background: #0d0d0d !important; color: #f0ede8 !important; }
h1 { font-family: 'Syne', sans-serif !important; font-size: 2.6rem !important; font-weight: 800 !important;
     background: linear-gradient(135deg, #e8ff4d 0%, #00e5c8 100%);
     -webkit-background-clip: text !important; -webkit-text-fill-color: transparent !important; }
.subtitle { color: #888 !important; font-size: 0.95rem !important; margin-bottom: 2rem !important; }
button.primary { background: linear-gradient(135deg, #e8ff4d, #b8ff00) !important; color: #0d0d0d !important;
    font-family: 'Syne', sans-serif !important; font-weight: 700 !important; border: none !important;
    border-radius: 10px !important; padding: 12px 28px !important; }
.gr-textbox input, .gr-textbox textarea { background: #111 !important; border: 1px solid #2e2e2e !important;
    border-radius: 10px !important; color: #f0ede8 !important; font-family: 'Syne', sans-serif !important;
    font-size: 1.4rem !important; font-weight: 700 !important; text-align: center !important; }
label span { color: #888 !important; font-size: 0.82rem !important; text-transform: uppercase !important; }
"""

with gr.Blocks(css=css, title="Mask Detector") as demo:
    gr.HTML("""
        <h1>Mask Detector</h1>
        <p class="subtitle">Upload a photo — the model detects whether a mask is worn.</p>
    """)

    with gr.Row():
        with gr.Column(scale=1):
            img_input = gr.Image(type="pil", label="Input Image", height=320)
            btn = gr.Button("Detect →", variant="primary")

        with gr.Column(scale=1):
            label_out = gr.Textbox(label="Prediction", interactive=False, lines=1)
            conf_out  = gr.Textbox(label="Confidence", interactive=False, lines=1)

            gr.HTML("""
                <div style="margin-top:24px; padding:16px; background:#111;
                            border:1px solid #222; border-radius:12px; color:#666; font-size:0.82rem; line-height:1.6;">
                    <strong style="color:#555;">Model Info</strong><br>
                    Input: 150×150 grayscale &nbsp;|&nbsp; Output: sigmoid<br><br>
                    😷 &nbsp;<span style="color:#00e5c8">Mask</span> — face covering detected<br>
                    🚫 &nbsp;<span style="color:#ff6b6b">No Mask</span> — no covering detected
                </div>
            """)

    btn.click(fn=predict, inputs=img_input, outputs=[label_out, conf_out])
    img_input.change(fn=predict, inputs=img_input, outputs=[label_out, conf_out])

if __name__ == "__main__":
    demo.launch(share=True)