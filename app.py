import streamlit as st
import cv2
from ultralytics import YOLO
import tempfile
import os

st.set_page_config(
    page_title="AI Object Detection",
    page_icon="🎯",
    layout="centered"
)

st.title("🎯 AI Object Detection & Tracking")
st.write("Upload a video to detect and track objects using YOLO.")

st.divider()

uploaded_file = st.file_uploader(
    "Upload your video",
    type=["mp4", "avi", "mov"]
)

if uploaded_file is not None:

    st.video(uploaded_file)

    if st.button("Detect Objects 🚀"):

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".mp4"
        ) as temp_file:
            temp_file.write(uploaded_file.read())
            video_path = temp_file.name

        try:
            with st.spinner("Loading YOLO model..."):
                model = YOLO("yolo11n.pt")

            cap = cv2.VideoCapture(video_path)

            if not cap.isOpened():
                st.error("Unable to open video.")
            else:
                st.success("Object Detection Started!")

                output = st.empty()
                progress = st.progress(0)

                total_frames = int(
                    cap.get(cv2.CAP_PROP_FRAME_COUNT)
                )

                frame_count = 0

                while True:
                    ret, frame = cap.read()

                    if not ret:
                        break

                    results = model.track(
                        frame,
                        persist=True,
                        tracker="bytetrack.yaml",
                        conf=0.3
                    )

                    annotated = results[0].plot()

                    annotated = cv2.cvtColor(
                        annotated,
                        cv2.COLOR_BGR2RGB
                    )

                    output.image(
                        annotated,
                        channels="RGB",
                        use_container_width=True
                    )

                    frame_count += 1

                    if total_frames > 0:
                        progress.progress(
                            min(frame_count / total_frames, 1.0)
                        )

                cap.release()

                st.success("Detection and Tracking Completed! 🎉")

        finally:
            if os.path.exists(video_path):
                os.remove(video_path)

st.divider()
st.caption("Developed using Python, OpenCV, YOLO and Streamlit")
st.caption("CodeAlpha AI Internship")