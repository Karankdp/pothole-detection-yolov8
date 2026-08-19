"""
Pothole Detection - Streamlit App
----------------------------------
Interactive demo for the YOLOv8 pothole detector trained earlier in this notebook.

Run locally:
    pip install streamlit ultralytics opencv-python-headless pillow pandas
    streamlit run app.py

Or from Colab, see the next cell for a localtunnel-based launch.
By default this looks for `best.pt` in the same folder as app.py.
"""

import os
import tempfile
import time

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="Pothole Detector", page_icon="\U0001F573\uFE0F", layout="wide")


# ----------------------------------------------------------------------
# Model loading
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_model(weights_path: str):
    return YOLO(weights_path)


def get_model(weights_path: str):
    if not os.path.exists(weights_path):
        return None, f"Weights file not found: `{weights_path}`"
    try:
        return load_model(weights_path), None
    except Exception as e:
        return None, f"Failed to load model: {e}"


# ----------------------------------------------------------------------
# Sidebar - settings
# ----------------------------------------------------------------------
st.sidebar.title("\U0001F573\uFE0F Pothole Detector")
st.sidebar.caption("YOLOv8 road-damage detection")

weights_path = st.sidebar.text_input(
    "Model weights path", value="best.pt",
    help="Path to your trained best.pt (or best.onnx).",
)
conf_threshold = st.sidebar.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
iou_threshold = st.sidebar.slider("IoU threshold (NMS)", 0.1, 0.9, 0.45, 0.05)
img_size = st.sidebar.selectbox("Inference image size", [320, 480, 640, 960], index=2)

st.sidebar.divider()
mode = st.sidebar.radio("Input type", ["Image", "Video"])

model, load_error = get_model(weights_path)
if load_error:
    st.sidebar.error(load_error)
else:
    st.sidebar.success("Model loaded")


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
st.title("Pothole Detection")
st.write(
    "Upload a road image or video and the model will draw bounding boxes "
    "around detected potholes. Adjust the confidence/IoU thresholds in the "
    "sidebar to trade off precision vs. recall."
)

if model is None:
    st.warning(
        "No model loaded yet. Set a valid weights path in the sidebar "
        "(train one earlier in this notebook, then copy best.pt next to this app)."
    )
    st.stop()


def run_inference(image_bgr: np.ndarray):
    results = model.predict(
        source=image_bgr, conf=conf_threshold, iou=iou_threshold,
        imgsz=img_size, verbose=False,
    )
    return results[0]


def boxes_to_dataframe(result) -> pd.DataFrame:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return pd.DataFrame(columns=["#", "confidence", "x1", "y1", "x2", "y2"])
    rows = []
    for i, b in enumerate(boxes, start=1):
        xyxy = b.xyxy[0].tolist()
        rows.append({
            "#": i,
            "confidence": round(float(b.conf[0]), 3),
            "x1": round(xyxy[0], 1), "y1": round(xyxy[1], 1),
            "x2": round(xyxy[2], 1), "y2": round(xyxy[3], 1),
        })
    return pd.DataFrame(rows)


# ---------------------------- Image mode -------------------------------
if mode == "Image":
    uploaded_file = st.file_uploader(
        "Upload a road image", type=["jpg", "jpeg", "png", "bmp", "webp"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        image_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

        with st.spinner("Running detection..."):
            result = run_inference(image_bgr)

        annotated_bgr = result.plot()
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original")
            st.image(image, use_container_width=True)
        with col2:
            st.subheader("Detections")
            st.image(annotated_rgb, use_container_width=True)

        n_detections = 0 if result.boxes is None else len(result.boxes)
        st.metric("Potholes detected", n_detections)

        df = boxes_to_dataframe(result)
        if not df.empty:
            st.dataframe(df, use_container_width=True, hide_index=True)

        out_path = os.path.join(tempfile.gettempdir(), "annotated.jpg")
        cv2.imwrite(out_path, annotated_bgr)
        with open(out_path, "rb") as f:
            st.download_button(
                "Download annotated image", f, file_name="pothole_detections.jpg",
                mime="image/jpeg",
            )
    else:
        st.info("Upload an image to get started.")

# ---------------------------- Video mode --------------------------------
# ---------------------------- Video mode --------------------------------
else:
    uploaded_video = st.file_uploader("Upload a road video", type=["mp4", "mov", "avi", "mkv"])

    if uploaded_video is not None:
        in_path = os.path.join(tempfile.gettempdir(), uploaded_video.name)
        with open(in_path, "wb") as f:
            f.write(uploaded_video.read())

        st.video(in_path)

        if st.button("Run detection on video", type="primary"):
            import imageio.v2 as imageio

            out_path = os.path.join(tempfile.gettempdir(), "annotated_video.mp4")

            try:
                reader = imageio.get_reader(in_path)
                meta = reader.get_meta_data()
                fps = meta.get("fps", 25)
                total_frames = meta.get("nframes", None)
                if not total_frames or total_frames == float("inf"):
                   total_frames = 0

                writer = imageio.get_writer(
                out_path, fps=fps, codec="libx264", quality=8,
                output_params=['-movflags', '+faststart', '-pix_fmt', 'yuv420p']
                  )
                ...

                progress = st.progress(0, text="Processing frames...")
                frame_count = 0
                total_detections = 0
                start = time.time()

                for frame_rgb in reader:
                    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                    result = model.predict(
                        source=frame_bgr, conf=conf_threshold, iou=iou_threshold,
                        imgsz=img_size, verbose=False,
                    )[0]
                    total_detections += 0 if result.boxes is None else len(result.boxes)

                    annotated_bgr = result.plot()
                    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
                    writer.append_data(annotated_rgb)

                    frame_count += 1
                    if total_frames:
                        progress.progress(
                            min(frame_count / total_frames, 1.0),
                            text=f"Processing frames... {frame_count}/{total_frames}",
                        )

                reader.close()
                writer.close()
                elapsed = time.time() - start

                if frame_count == 0:
                    st.error("No frames were read from this video. The file may be corrupted or in an unsupported format.")
                else:
                    st.success(f"Processed {frame_count} frames in {elapsed:.1f}s.")
                    st.metric("Total pothole detections (across all frames)", total_detections)

                    st.video(out_path)
                    with open(out_path, "rb") as f:
                        st.download_button(
                            "Download annotated video", f, file_name="pothole_detections.mp4",
                            mime="video/mp4",
                        )

            except Exception as e:
                st.error(f"Could not process this video: {e}")
    else:
        st.info("Upload a video to get started.")

st.divider()
st.caption(
    "Model: YOLOv8 fine-tuned on the Annotated Potholes Image Dataset (Kaggle). "
    "This is a demo tool - detections are not a substitute for professional road inspection."
)
