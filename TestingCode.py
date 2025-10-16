import os
import torch
import torchaudio
import numpy as np
import cv2
from PIL import Image
import pickle
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from torchaudio.transforms import MelSpectrogram
from torchvision import models,transforms
from sklearn.metrics.pairwise import cosine_similarity

# Load the stored cross-modal embeddings
with open("/content/drive/MyDrive/TrainingData1/Model/cross_modal_embeddings.pkl", "rb") as f:
    cross_modal_embeddings = pickle.load(f)

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Image embedding model
class ImageEmbeddingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        resnet = models.resnet50(pretrained=True)
        self.feature_extractor = torch.nn.Sequential(*list(resnet.children())[:-1])  # Remove last layer
    def forward(self, x):
        x = self.feature_extractor(x)
        return x.view(x.size(0), -1)

# Initialize the image model
image_model = ImageEmbeddingModel().to(device).eval()
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Function to extract image embeddings from frames
def extract_image_embedding_from_video(video_path):
    cap = cv2.VideoCapture(video_path)
    frame_embeddings = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(frame)
        image = transform(image).unsqueeze(0).to(device)
        with torch.no_grad():
            embedding = image_model(image).cpu().numpy().flatten()
        frame_embeddings.append(embedding)
    cap.release()
    return np.mean(frame_embeddings, axis=0) if frame_embeddings else np.array([])

# Audio extraction function using ffmpeg
def extract_audio(video_path, output_audio_path):
    os.system(f"ffmpeg -i '{video_path}' -vn -acodec pcm_s16le -ar 22050 '{output_audio_path}'")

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

def get_audio_embedding(audio_path):
    return audio_model.get_embedding(audio_path)

# Path to the test videos folder
TEST_PATH = "/content/drive/MyDrive/SaiVideoTest"  # Change this to the correct path
AUDIO_TEST_PATH = "/content/drive/MyDrive/SaiTestingData"  # Path to the audio test folder

# Emotions to match
emotions = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad"]

# Dictionary to store test video embeddings
test_video_embeddings = {}

# Process each test video and extract embeddings
for emotion in emotions:
    video_path = os.path.join(TEST_PATH, f"{emotion}.mp4")
    if os.path.exists(video_path):
        print(f"Extracting embedding for {emotion}...")
        test_video_embeddings[emotion] = extract_image_embedding_from_video(video_path)

# Compute similarity scores for each class and emotion
similarity_scores = {}

for class_name, subclasses in cross_modal_embeddings.items():
    similarity_scores[class_name] = {}
    for emotion in emotions:
        max_similarity = 0
        for subclass_name, embeddings in subclasses.items():
            if "image_embeddings" in embeddings and len(embeddings["image_embeddings"]) > 0:
                mean_embedding = embeddings["image_embeddings"]
                if emotion in test_video_embeddings and len(test_video_embeddings[emotion]) > 0:
                    similarity = cosine_similarity(
                        [test_video_embeddings[emotion]], [mean_embedding]
                    )[0][0]
                    max_similarity = max(max_similarity, similarity)
        similarity_scores[class_name][emotion] = max_similarity

# Find the class with the most matches (assigning a score of 1 for the highest similarity in each emotion)
class_match_scores = {class_name: 0 for class_name in similarity_scores.keys()}

for emotion in emotions:
    max_similarity = 0
    best_class = None

    # Find the class with the highest similarity for this emotion
    for class_name, scores in similarity_scores.items():
        if scores[emotion] > max_similarity:
            max_similarity = scores[emotion]
            best_class = class_name

    # Assign a score of 1 to the class with the highest similarity for this emotion
    if best_class:
        class_match_scores[best_class] += 1

# Display the similarity scores
print("\nSimilarity Scores:")
for class_name, scores in similarity_scores.items():
    print(f"\nClass: {class_name}")
    for emotion, score in scores.items():
        print(f"  {emotion}: {score:.4f}")

# Create a DataFrame from the similarity scores
df = pd.DataFrame.from_dict(similarity_scores, orient="index", columns=emotions)
# Plot as a heatmap (confusion matrix style)
plt.figure(figsize=(8, 6))
sns.heatmap(df, annot=True, fmt=".4f", cmap="Blues", linewidths=0.5)
# Labels
plt.xlabel("Emotions")
plt.ylabel("Train Class")
plt.title("Image Similarity Score Matrix")
# Show the plot
plt.show()

# Display the class with the most emotion matches
max_matching_class = max(class_match_scores, key=class_match_scores.get)
max_match_score = class_match_scores[max_matching_class]+1

print(f"\nClass with the most emotion matches: {max_matching_class} (Matched emotions: {max_match_score})")

# Extract audio embeddings for each emotion in the test videos
test_audio_embeddings = {}
for emotion in emotions:
    audio_path = os.path.join(AUDIO_TEST_PATH, f"{emotion}.mp4")
    if os.path.exists(audio_path):
        print(f"Extracting audio embedding for {emotion}...")
        test_audio_embeddings[emotion] = get_audio_embedding(audio_path)

# Dictionary to store audio embeddings for max_matching_class
selected_audio_embeddings = {}

# Check if a max_matching_class was identified
if max_matching_class:
    print(f"\nExtracting audio embeddings for the matched class: {max_matching_class}")
    matched_subclasses = cross_modal_embeddings[max_matching_class]

    for emotion in emotions:
        if emotion in matched_subclasses:
            audio_embedding = matched_subclasses[emotion].get("audio_embeddings", [])
            if len(audio_embedding) > 0:
                selected_audio_embeddings[emotion] = audio_embedding
                print(f"Audio embedding extracted for emotion: {emotion}")
            else:
                selected_audio_embeddings[emotion] = None
                print(f"No audio embedding available for emotion: {emotion}")
        else:
            selected_audio_embeddings[emotion] = None
            print(f"Emotion {emotion} not found in class {max_matching_class}")
else:
    print("\nNo class matched at least 4 emotions. Audio embedding extraction skipped.")

# Store audio embeddings for each class and emotion
audio_test_embeddings = {}

for class_name in os.listdir(AUDIO_TEST_PATH):
    class_path = os.path.join(AUDIO_TEST_PATH, class_name)
    if os.path.isdir(class_path):
        print(f"Processing class: {class_name}")
        audio_test_embeddings[class_name] = {}

        for emotion in emotions:
            emotion_path = os.path.join(class_path, f"{emotion}.mp4")
            if os.path.exists(emotion_path):
                audio_path = os.path.join(class_path, f"{emotion}_audio.wav")
                # Extract audio from the video
                extract_audio(emotion_path, audio_path)

                # Extract and store the audio embedding
                if os.path.exists(audio_path):
                    test_audio_embedding = get_audio_embedding(audio_path)
                    audio_test_embeddings[class_name][emotion] = test_audio_embedding
                else:
                    print(f"Failed to extract audio for {emotion} in class {class_name}.")
            else:
                print(f"Video file for {emotion} not found in class {class_name}.")

# Function to compute cosine similarity
def compute_similarity(embedding1, embedding2):
    return cosine_similarity(embedding1.reshape(1, -1), embedding2.reshape(1, -1))[0][0]

# Initialize dictionary to store similarity scores
similarity_scores = {class_name: {} for class_name in audio_test_embeddings.keys()}

# Initialize scores for each class
class_scores = {class_name: 0 for class_name in audio_test_embeddings.keys()}

print("\nAudio Similarity Scores\n")

# Compare each emotion and assign points to the highest similarity
for emotion in emotions:
    max_similarity = -1
    best_class = None

    for class_name, embeddings in audio_test_embeddings.items():
        if emotion in embeddings:
            similarity = compute_similarity(selected_audio_embeddings[emotion], embeddings[emotion])
            #print(f"{class_name}-{emotion}: {similarity:.4f}")

            # Store the similarity score
            similarity_scores[class_name][emotion] = similarity

            # Determine the class with the highest similarity
            if similarity > max_similarity:
                max_similarity = similarity
                best_class = class_name
    # Assign a point to the class with the highest similarity for this emotion
    if best_class:
        class_scores[best_class] += 1

# Display the similarity scores in the desired format
print("\nSimilarity Scores:")
for class_name, scores in similarity_scores.items():
    print(f"\nClass: {class_name}")
    for emotion, score in scores.items():
        print(f"  {emotion}: {score:.4f}")

# Create a DataFrame from the similarity scores
df = pd.DataFrame.from_dict(similarity_scores, orient="index", columns=emotions)
# Plot as a heatmap (confusion matrix style)
plt.figure(figsize=(8, 6))
sns.heatmap(df, annot=True, fmt=".4f", cmap="Blues", linewidths=0.5)
# Labels
plt.xlabel("Emotions")
plt.ylabel("Test Class")
plt.title("Audio Similarity Score Matrix")
# Show the plot
plt.show()

# Determine the class with the highest total score
optimal_class = max(class_scores, key=class_scores.get)
optimal_class_score=class_scores[optimal_class]
#print("\nFinal Scores:")
#for class_name, score in class_scores.items():
#    print(f"Class: {class_name}, Score: {score}")

print(f"\nOptimal class match based on similarity: {optimal_class} (Matched emotions: {optimal_class_score})")
