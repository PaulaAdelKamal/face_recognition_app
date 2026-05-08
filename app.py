import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase, RTCConfiguration, WebRtcMode
import av
import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
from pymilvus import connections, Collection

st.set_page_config(page_title="Real-Time Face Recognition", layout="wide")

st.title("Real-Time Face Recognition")
st.write("This app uses MTCNN for face detection, FaceNet for embeddings, and Milvus for fast similarity search.")

# Milvus Configuration
MILVUS_HOST = "localhost"
MILVUS_PORT = "19530"
COLLECTION_NAME = "face_recognition"
DISTANCE_THRESHOLD = 0.8  # Threshold for L2 distance (lower means closer)

# IP Camera Option (User requested to leave as comment for exec)
# IP_CAMERA_URL = "http://your_ip_camera_stream_url_here"

@st.cache_resource
def load_models():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    mtcnn = MTCNN(keep_all=True, device=device)
    resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)
    return mtcnn, resnet, device

@st.cache_resource
def load_milvus():
    try:
        connections.connect("default", host=MILVUS_HOST, port=MILVUS_PORT)
        collection = Collection(COLLECTION_NAME)
        collection.load()
        return collection
    except Exception as e:
        st.error(f"Failed to connect to Milvus or load collection: {e}")
        return None

mtcnn, resnet, device = load_models()
collection = load_milvus()

class FaceRecognitionProcessor(VideoTransformerBase):
    def __init__(self):
        self.mtcnn = mtcnn
        self.resnet = resnet
        self.device = device
        self.collection = collection

    def recognize_face(self, face_tensor):
        if self.collection is None:
            return "Unknown"
            
        with torch.no_grad():
            embedding = self.resnet(face_tensor.unsqueeze(0)).cpu().numpy().tolist()
        
        search_params = {
            "metric_type": "L2",
            "params": {"nprobe": 10},
        }
        
        results = self.collection.search(
            data=embedding,
            anns_field="embedding",
            param=search_params,
            limit=1,
            output_fields=["name"]
        )
        
        if results and len(results[0]) > 0:
            hit = results[0][0]
            if hit.distance < DISTANCE_THRESHOLD:
                return hit.entity.get("name")
        return "Unknown"

    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")
        
        # Convert BGR to RGB for MTCNN
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Detect faces
        boxes, _ = self.mtcnn.detect(img_rgb)
        
        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2 = [int(b) for b in box]
                
                # Ensure box is within image bounds
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
                
                # Crop and resize face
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
                
                # Draw bounding box and label
                color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                cv2.putText(img, name, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        return img

st.write("### Camera Stream")
st.write("Allow camera access to start recognition. If using an IP Camera, stream settings can be configured.")

# WebRTC streaming
RTC_CONFIGURATION = RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})

webrtc_streamer(
    key="face-recognition",
    mode=WebRtcMode.SENDRECV,
    rtc_configuration=RTC_CONFIGURATION,
    video_processor_factory=FaceRecognitionProcessor,
    media_stream_constraints={"video": True, "audio": False},
    async_processing=True,
)
