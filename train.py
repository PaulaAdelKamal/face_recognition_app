import os
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
from PIL import Image
from pymilvus import (
    connections,
    FieldSchema, CollectionSchema, DataType,
    Collection, utility
)

# Configuration
DATA_DIR = "data"
MILVUS_HOST = "localhost"
MILVUS_PORT = "19530"
COLLECTION_NAME = "face_recognition"
EMBEDDING_DIM = 512

def connect_milvus():
    print(f"Connecting to Milvus at {MILVUS_HOST}:{MILVUS_PORT}...")
    connections.connect("default", host=MILVUS_HOST, port=MILVUS_PORT)
    print("Connected to Milvus.")

def create_collection():
    if utility.has_collection(COLLECTION_NAME):
        print(f"Collection {COLLECTION_NAME} already exists. Dropping it for fresh training...")
        utility.drop_collection(COLLECTION_NAME)

    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="name", dtype=DataType.VARCHAR, max_length=200),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM)
    ]
    schema = CollectionSchema(fields, description="Face recognition embeddings")
    collection = Collection(name=COLLECTION_NAME, schema=schema)
    
    # Create Index
    index_params = {
        "metric_type": "L2",
        "index_type": "IVF_FLAT",
        "params": {"nlist": 128}
    }
    collection.create_index(field_name="embedding", index_params=index_params)
    print(f"Collection '{COLLECTION_NAME}' created and indexed.")
    return collection

def main():
    if not os.path.exists(DATA_DIR):
        print(f"Data directory '{DATA_DIR}' not found. Please create it and add subfolders with images.")
        return

    # Initialize models
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    mtcnn = MTCNN(keep_all=False, device=device)
    resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

    connect_milvus()
    collection = create_collection()

    names = []
    embeddings = []

    # Iterate through data directory
    for person_name in os.listdir(DATA_DIR):
        person_dir = os.path.join(DATA_DIR, person_name)
        if not os.path.isdir(person_dir):
            continue
            
        print(f"Processing images for: {person_name}")
        for img_name in os.listdir(person_dir):
            if not img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue
                
            img_path = os.path.join(person_dir, img_name)
            try:
                img = Image.open(img_path).convert('RGB')
                # Detect and crop face
                face = mtcnn(img)
                if face is None:
                    print(f"  No face detected in {img_name}")
                    continue
                    
                # Generate embedding
                # MTCNN returns a 3D tensor, we need to add batch dimension for Resnet
                face_tensor = face.unsqueeze(0).to(device)
                with torch.no_grad():
                    embedding = resnet(face_tensor).squeeze(0).cpu().numpy().tolist()
                
                names.append(person_name)
                embeddings.append(embedding)
                print(f"  Successfully processed {img_name}")
                
            except Exception as e:
                print(f"  Error processing {img_path}: {e}")

    if names:
        # Insert into Milvus
        data = [
            names,
            embeddings
        ]
        collection.insert(data)
        collection.flush()
        print(f"\nSuccessfully inserted {len(names)} faces into Milvus.")
    else:
        print("\nNo faces were processed successfully.")

if __name__ == "__main__":
    main()
