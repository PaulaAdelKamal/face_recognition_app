# Real-Time Face Recognition Application

This project is a high-performance, real-time face recognition application built with Streamlit, PyTorch, and Milvus. It captures video from a webcam or IP camera, detects faces, and identifies individuals by matching them against a Milvus vector database.

## Architecture

* **Frontend & Streaming:** Built with **Streamlit** and `streamlit-webrtc` for handling real-time video streaming directly within the browser using WebRTC protocols.
* **Face Detection:** Uses **MTCNN** (Multi-task Cascaded Convolutional Networks) to extract face bounding boxes from live video frames.
* **Face Embedding extraction:** Uses **FaceNet** (InceptionResnetV1) to generate 512-dimensional vector embeddings for the detected faces.
* **Vector Database:** Uses **Milvus** (Standalone version deployed via Docker) to store and query face embeddings using high-speed similarity search.

## Features

* **Real-Time Video Processing:** Uses WebRTC to capture and process video streams directly in the browser with minimal latency.
* **Performance Optimization:** Processes every 5th frame and downscales the detection image by 50% to maintain a smooth framerate and ensure the application remains highly responsive.
* **Unknown Face Tracking:** Automatically crops and saves faces that fall below the recognition threshold (unknown identities), subject to a 5-second cooldown timer to prevent spam.
* **Dashboard for Labeling:** A built-in Streamlit UI tab ("Unknown Faces Dashboard") to review saved unknown faces and easily label them to add to the training database.
* **Batch Training Script:** A standalone `train.py` script that processes categorized images in the `data` directory, extracts face embeddings, and bulk-inserts them into the Milvus collection.

## Libraries & Tech Stack

* **Python Frameworks:** `streamlit`, `streamlit-webrtc`
* **Machine Learning / Vision:** `facenet-pytorch`, `torch`, `torchvision`, `opencv-python-headless` (OpenCV), `Pillow`, `numpy`
* **Vector Database:** `pymilvus` (Milvus Python SDK)
* **Deployment:** Docker & Docker Compose (for Milvus Standalone, MinIO, and Etcd services)

## Setup

### Prerequisites
* Python 3.8+
* Docker and Docker Compose
* CUDA toolkit (Optional, but highly recommended for GPU acceleration)

### 1. Clone/Setup the Project
Ensure you are in the project root directory containing the `app.py`, `train.py`, and `docker-compose.yml`.

### 2. Install Dependencies
It is recommended to use a virtual environment:
```bash
python -m venv .venv

# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Prepare the Data
Create a `data` folder in the project root. Inside `data`, create a folder for each person you want to recognize, and place their reference images inside.
```text
data/
├── Person_A/
│   ├── image1.jpg
│   └── image2.jpg
└── Person_B/
    ├── image1.jpg
    └── image2.jpg
```

## Deployment

### 1. Start the Milvus Vector Database
This application uses Milvus standalone, which requires `etcd` and `MinIO`. Start them using the provided `docker-compose.yml`:
```bash
docker-compose up -d
```
Wait a few seconds for the Milvus server to fully initialize. It will be available on `localhost:19530`.

### 2. Train the Database
Run the training script to process the images in your `data` folder, generate FaceNet embeddings, and insert them into Milvus:
```bash
python train.py
```
*Note: Whenever you label new faces in the UI or add new folders to the data directory, you should run this script again to update the database.*

### 3. Run the Streamlit Application
Start the real-time recognition interface:
```bash
streamlit run app.py
```
Open your browser and navigate to the local URL provided by Streamlit (usually `http://localhost:8501`). Grant camera permissions when prompted.

---

## Under the Hood: MTCNN, FaceNet, and Milvus (FAISS)

### MTCNN (Multi-task Cascaded Convolutional Networks)
MTCNN is a deep learning framework designed to detect faces and facial landmarks in images. It operates in three cascaded stages:
1. **Proposal Network (P-Net):** Quickly scans the image to identify potential face regions.
2. **Refine Network (R-Net):** Filters out false positives from the P-Net.
3. **Output Network (O-Net):** Refines the bounding boxes and outputs five facial landmarks (eyes, nose, mouth corners).

In this project, MTCNN ensures that even faces under varying lighting or slight angles are detected accurately and cropped for the embedding network.

### FaceNet (InceptionResnetV1)
FaceNet is a facial recognition system developed by Google. Instead of recognizing specific identities directly, FaceNet maps faces to a multi-dimensional Euclidean space (a 512-dimensional vector embedding). The distance between these embeddings corresponds directly to facial similarity: faces of the same person are clustered closely together, while faces of different people are far apart. 

We use a PyTorch implementation (`facenet-pytorch`) based on the `InceptionResnetV1` architecture pretrained on the massive `vggface2` dataset.

### Milvus and FAISS Integration
Milvus is an open-source vector database built for scalable similarity search and AI applications. When we feed a live face embedding to Milvus, it rapidly calculates the L2 distance between the live face and all stored faces in the database.

Under the hood, Milvus integrates powerful approximate nearest neighbor (ANN) search libraries like **FAISS (Facebook AI Similarity Search)**. FAISS allows Milvus to cluster and index the dense embeddings (using the `IVF_FLAT` index as configured in our `train.py`) to perform nearest-neighbor searches in milliseconds. This underlying FAISS optimization makes our real-time recognition smooth, scalable, and highly accurate even if the database grows to contain thousands of face identities.
