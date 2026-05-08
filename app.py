import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration, WebRtcMode
import av
import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
from pymilvus import MilvusClient
import time
import os
import shutil
from PIL import Image

st.set_page_config(page_title="Real-Time Face Recognition", layout="wide")

st.title("Real-Time Face Recognition")

os.makedirs("unknown_faces", exist_ok=True)
os.makedirs("data", exist_ok=True)

# Milvus Configuration
MILVUS_HOST = "localhost"
MILVUS_PORT = "19530"
COLLECTION_NAME = "face_recognition"
DISTANCE_THRESHOLD = 0.8  # Threshold for L2 distance (lower means closer)

# IP Camera Option (User requested to leave as comment for exec)
IP_CAMERA_URL = "https://192.168.137.237:8080"

@st.cache_resource
def load_models():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    mtcnn = MTCNN(keep_all=True, device=device)
    resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)
    return mtcnn, resnet, device

@st.cache_resource
def load_milvus():
    try:
        client = MilvusClient(uri=f"http://{MILVUS_HOST}:{MILVUS_PORT}")
        client.load_collection(COLLECTION_NAME)
        return client
    except Exception as e:
        st.error(f"Failed to connect to Milvus or load collection: {e}")
        return None

mtcnn, resnet, device = load_models()
client = load_milvus()

class FaceRecognitionProcessor(VideoProcessorBase):
    def __init__(self):
        self.mtcnn = mtcnn
        self.resnet = resnet
        self.device = device
        self.client = client
        self.frame_count = 0
        self.last_results = []  # Stores (x1, y1, x2, y2, name, color)
        self.last_unknown_save_time = 0
        self.unknown_save_cooldown = 5.0 # seconds

    def recognize_face(self, face_tensor):
        if self.client is None:
            return "Unknown"
            
        with torch.no_grad():
            embedding = self.resnet(face_tensor.unsqueeze(0)).cpu().numpy().tolist()
        
        search_params = {
            "metric_type": "L2",
            "params": {"nprobe": 10},
        }
        
        results = self.client.search(
            collection_name=COLLECTION_NAME,
            data=embedding,
            search_params=search_params,
            limit=1,
            output_fields=["name"]
        )
        
        if results and len(results[0]) > 0:
            hit = results[0][0]
            if hit.get("distance", float("inf")) < DISTANCE_THRESHOLD:
                return hit["entity"].get("name", "Unknown")
        return "Unknown"

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        
        self.frame_count += 1
        
        # Process every 5th frame to avoid lag while keeping updates smooth
        if self.frame_count % 5 == 0:
            self.last_results = []
            
            # Downscale image for faster MTCNN face detection (improves stability)
            scale_factor = 0.5
            small_img = cv2.resize(img, (0, 0), fx=scale_factor, fy=scale_factor)
            
            # Convert BGR to RGB for MTCNN
            small_img_rgb = cv2.cvtColor(small_img, cv2.COLOR_BGR2RGB)
            
            # Detect faces on the smaller image
            boxes, _ = self.mtcnn.detect(small_img_rgb)
            
            if boxes is not None:
                # Convert original image to RGB for FaceNet extraction
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                for box in boxes:
                    # Scale boxes back to original image size
                    x1, y1, x2, y2 = [int(b / scale_factor) for b in box]
                    
                    # Ensure box is within image bounds
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
                    
                    # Crop and resize face from high-res image
                    face = img_rgb[y1:y2, x1:x2]
                    if face.size == 0:
                        continue
                    
                    # Convert to tensor for Resnet
                    face_resized = cv2.resize(face, (160, 160))
                    face_tensor = torch.tensor(face_resized).float().permute(2, 0, 1).to(self.device)
                    
                    # Normalize exactly as facenet_pytorch expects
                    face_tensor = (face_tensor - 127.5) / 128.0
                    
                    # Recognize
                    name = self.recognize_face(face_tensor)
                    
                    if name == "Unknown":
                        current_time = time.time()
                        if current_time - self.last_unknown_save_time > self.unknown_save_cooldown:
                            # Save face crop
                            save_path = os.path.join("unknown_faces", f"unknown_{int(current_time)}.jpg")
                            face_bgr = cv2.cvtColor(face, cv2.COLOR_RGB2BGR)
                            cv2.imwrite(save_path, face_bgr)
                            self.last_unknown_save_time = current_time
                            
                    # Cache result
                    color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                    self.last_results.append((x1, y1, x2, y2, name, color))

        # Draw cached bounding boxes and labels
        for x1, y1, x2, y2, name, color in self.last_results:
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, name, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        return av.VideoFrame.from_ndarray(img, format="bgr24")

tab1, tab2 = st.tabs(["Live Recognition", "Unknown Faces Dashboard"])

with tab1:
    st.write("### Camera Stream")
    st.write("Allow camera access to start recognition. If using an IP Camera, stream settings can be configured.")
    
    # WebRTC streaming
    RTC_CONFIGURATION = RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})
    
    webrtc_streamer(
        key="face-recognition",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTC_CONFIGURATION,
        video_processor_factory=FaceRecognitionProcessor,
        media_stream_constraints={
            "video": {
                "width": {"ideal": 1280, "min": 640}, 
                "height": {"ideal": 720, "min": 360}
            }, 
            "audio": False
        },
        async_processing=True,
    )

with tab2:
    st.write("### Unknown Faces Dashboard")
    st.write("Review and label unknown faces detected by the camera.")
    
    unknown_dir = "unknown_faces"
    data_dir = "data"
    
    # Get list of existing names from data directory
    existing_names = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
    
    # List images in unknown_faces
    unknown_images = [f for f in os.listdir(unknown_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
    
    if not unknown_images:
        st.info("No unknown faces found.")
    else:
        # Display them in a grid
        cols = st.columns(3)
        for i, img_name in enumerate(unknown_images):
            img_path = os.path.join(unknown_dir, img_name)
            with cols[i % 3]:
                # use_container_width is modern streamilt but use_column_width works too
                st.image(img_path, use_container_width=True)
                
                # Form for labeling
                with st.form(key=f"form_{img_name}"):
                    selected_name = st.selectbox("Select existing name", ["<New Person>"] + existing_names, key=f"sel_{img_name}")
                    new_name = st.text_input("Or enter new name", key=f"txt_{img_name}")
                    
                    submit_button = st.form_submit_button(label="Save Label")
                    
                    if submit_button:
                        final_name = new_name.strip() if selected_name == "<New Person>" else selected_name
                        if not final_name:
                            st.error("Please provide a name.")
                        else:
                            try:
                                # Move image to data directory for future training
                                person_dir = os.path.join(data_dir, final_name)
                                os.makedirs(person_dir, exist_ok=True)
                                new_img_path = os.path.join(person_dir, img_name)
                                shutil.move(img_path, new_img_path)
                                
                                st.success(f"Moved to data/{final_name}! Run train.py when you want to update the face database.")
                                st.rerun()
                            except Exception as e:
                                st.error(f"Error processing: {e}")
