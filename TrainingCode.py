import os
import torch
import numpy as np
import cv2
from PIL import Image
from torchvision import models, transforms
from torchaudio.transforms import MelSpectrogram
import torchaudio
import matplotlib.pyplot as plt
import tensorflow as tf
import tensorflow_hub as hub
import librosa

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Path to the training data folder
TRAIN_PATH = "/content/drive/MyDrive/TrainingData1"  # Change this to the correct path

# Frame extraction function
def extract_frames(video_path, output_folder, fps=2):
    os.makedirs(output_folder, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    frame_rate = int(cap.get(cv2.CAP_PROP_FPS) / fps)
    count = 0
    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if count % frame_rate == 0:
            frame_path = os.path.join(output_folder, f"frame_{frame_idx:04d}.jpg")
            cv2.imwrite(frame_path, frame)
            frame_idx += 1
        count += 1
    cap.release()

# Audio extraction function
def extract_audio(video_path, output_audio_path):
    os.system(f"ffmpeg -i '{video_path}' -vn -acodec pcm_s16le -ar 22050 '{output_audio_path}'")

# Image embedding model
class ImageEmbeddingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        resnet = models.resnet50(pretrained=True)
        self.feature_extractor = torch.nn.Sequential(*list(resnet.children())[:-1])  # Remove last layer
    def forward(self, x):
        x = self.feature_extractor(x)
        return x.view(x.size(0), -1)

image_model = ImageEmbeddingModel().to(device).eval()
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Updated audio embedding extraction using VGGish
class AudioEmbeddingModel:
    def __init__(self):
        self.model = hub.load('https://tfhub.dev/google/vggish/1')
        self.sr = 16000  # Required sample rate for VGGish

    def get_embedding(self, audio_path):
        waveform, _ = librosa.load(audio_path, sr=self.sr)
        waveform_tensor = tf.convert_to_tensor(waveform, dtype=tf.float32)
        embeddings = self.model(waveform_tensor)
        return embeddings.numpy().mean(axis=0)  # Aggregate across frames if needed

audio_model = AudioEmbeddingModel()

# Extract image embedding
def get_image_embedding(image_path):
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(image)
    image = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        embedding = image_model(image)
    return embedding.cpu().numpy().flatten()

def get_audio_embedding(audio_path):
    return audio_model.get_embedding(audio_path)

# Store embeddings for each class and subclass
cross_modal_embeddings = {}

for class_name in os.listdir(TRAIN_PATH):
    class_path = os.path.join(TRAIN_PATH, class_name)
    if os.path.isdir(class_path):
        print(f"Processing class: {class_name}")
        cross_modal_embeddings[class_name] = {}
        for subclass_name in os.listdir(class_path):
            subclass_path = os.path.join(class_path, subclass_name)
            if os.path.isdir(subclass_path):
                print(f"  Processing subclass: {subclass_name}")
                # Initialize lists for collecting all embeddings
                all_image_embeddings = []
                all_audio_embeddings = []

                for file in os.listdir(subclass_path):
                    if file.endswith(".mp4"):
                        video_path = os.path.join(subclass_path, file)
                        frame_folder = os.path.join(subclass_path, "frames")
                        audio_path = os.path.join(subclass_path, "audio.wav")

                        # Extract frames and audio
                        extract_frames(video_path, frame_folder)
                        extract_audio(video_path, audio_path)

                        # Extract and store image embeddings (average over frames for one video)
                        frame_embeddings = []
                        for frame_file in os.listdir(frame_folder):
                            frame_path = os.path.join(frame_folder, frame_file)
                            frame_embeddings.append(get_image_embedding(frame_path))

                        if frame_embeddings:
                            video_image_mean = np.mean(frame_embeddings, axis=0)
                            all_image_embeddings.append(video_image_mean)

                        # Extract and store audio embedding for one video
                        audio_embedding = get_audio_embedding(audio_path)
                        all_audio_embeddings.append(audio_embedding)

                # Calculate the mean embeddings for all videos in this subclass
                mean_image_embedding = np.mean(all_image_embeddings, axis=0) if all_image_embeddings else np.array([])
                mean_audio_embedding = np.mean(all_audio_embeddings, axis=0) if all_audio_embeddings else np.array([])

                # Store the mean embeddings for the subclass
                cross_modal_embeddings[class_name][subclass_name] = {
                    "image_embeddings": mean_image_embedding,
                    "audio_embeddings": mean_audio_embedding
                }

                # Plot scatter plots for visual feedback
                if mean_image_embedding.size > 0:
                    plt.figure(figsize=(6, 4))
                    plt.scatter(range(len(mean_image_embedding)), mean_image_embedding, c='blue', label='Image Embedding')
                    plt.title(f"Mean Image Embedding: {class_name} - {subclass_name}")
                    plt.xlabel("Feature Index")
                    plt.ylabel("Feature Value")
                    plt.legend()
                    plt.show()

                if mean_audio_embedding.size > 0:
                    plt.figure(figsize=(6, 4))
                    plt.scatter(range(len(mean_audio_embedding)), mean_audio_embedding, c='green', label='Audio Embedding')
                    plt.title(f"Mean Audio Embedding: {class_name} - {subclass_name}")
                    plt.xlabel("Feature Index")
                    plt.ylabel("Feature Value")
                    plt.legend()
                    plt.show()

# Save embeddings to a file (optional)
import pickle
with open("cross_modal_embeddings.pkl", "wb") as f:
    pickle.dump(cross_modal_embeddings, f)

print("Feature extraction and storage complete.")
