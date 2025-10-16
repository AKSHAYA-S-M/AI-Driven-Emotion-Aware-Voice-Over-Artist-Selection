import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import cv2
import pygame
import threading
import os
import subprocess
import torch
import torchaudio
import numpy as np
import pickle
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from torchaudio.transforms import MelSpectrogram
from torchvision import models,transforms
from sklearn.metrics.pairwise import cosine_similarity

# Global variables to store paths
TEST_PATH_ENTERED = ""
AUDIO_PATH_ENTERED = ""
cap = None
is_playing = False

# Load the stored cross-modal embeddings
with open("cross_modal_embeddings.pkl", "rb") as f:
    cross_modal_embeddings = pickle.load(f)
    
# Emotions to match
emotions = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad"]
# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Function to browse for video directory
def browse_video():
    path = filedialog.askdirectory()
    video_entry.delete(0, tk.END)
    video_entry.insert(0, path)

# Function to browse for audio directory
def browse_audio():
    path = filedialog.askdirectory()
    audio_entry.delete(0, tk.END)
    audio_entry.insert(0, path)

def submit_details():
    global TEST_PATH_ENTERED, AUDIO_PATH_ENTERED, TEST_PATH, AUDIO_TEST_PATH
    TEST_PATH_ENTERED = video_entry.get().strip()
    AUDIO_PATH_ENTERED = audio_entry.get().strip()
    TEST_PATH = os.path.abspath(TEST_PATH_ENTERED)
    AUDIO_TEST_PATH = os.path.abspath(AUDIO_PATH_ENTERED)
    # Update the status immediately
    status_label.config(text="Processing Data.........")
    root.update_idletasks()  # Force the UI to update
    # Start processing in a new thread
    threading.Thread(target=process_data_thread).start()

def process_data_thread():
    process_and_match_emotions(TEST_PATH, AUDIO_TEST_PATH, emotions, cross_modal_embeddings)
    
    # Update GUI elements from main thread (optional: use after() if needed)
    play_button.pack(pady=10)
    
def process_data_thread():
    optimal_class, max_matching_class = process_and_match_emotions(
        TEST_PATH, AUDIO_TEST_PATH, emotions, cross_modal_embeddings
    )

    # Update GUI elements
    play_buttons_frame.pack(pady=10)
    status_label.config(text="Processing Completed! Click Play..")
    result_text = f"Selected Dubbing Artist based on the Similarity Scores: {optimal_class}"
    result_label.config(text=result_text)

# Function to play video and audio simultaneously inside GUI
def play_media():
    status_label.config(text="Playing the audio of selected dubbing artist along with the video of the Test Actor")
    threading.Thread(target=play_video_and_audio).start()

def play_video_and_audio():
    global cap, is_playing
    is_playing = True
    video_path = os.path.join(TEST_PATH, "Neutral.mp4") # Change this if you want dynamic path
    audio_path = best_audio_path_wav  # Change this if you want dynamic path

    # Load video and start audio
    cap = cv2.VideoCapture(video_path)
    pygame.mixer.init()
    pygame.mixer.music.load(audio_path)
    pygame.mixer.music.play()

    show_frame()

def play_video_only():
    status_label.config(text="Playing muted video of the Test Actor")
    threading.Thread(target=play_video_muted).start()

def play_audio_only():
    status_label.config(text="Playing the audio of selected dubbing artist")
    threading.Thread(target=play_audio_only_thread).start()

def play_video_muted():
    global cap, is_playing
    is_playing = True
    video_path = os.path.join(TEST_PATH, "Neutral.mp4")  # Update for dynamic path if needed
    cap = cv2.VideoCapture(video_path)
    show_frame()

def play_audio_only_thread():
    pygame.mixer.init()
    pygame.mixer.music.load(best_audio_path_wav)
    pygame.mixer.music.play()

def show_frame():
    global cap, is_playing
    if is_playing and cap is not None:
        ret, frame = cap.read()
        if ret:
            frame = cv2.resize(frame, (400, 300))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame)
            imgtk = ImageTk.PhotoImage(image=img)
            video_label.imgtk = imgtk
            video_label.configure(image=imgtk)
            video_label.after(30, show_frame)
        else:
            cap.release()
            pygame.mixer.music.stop()
            is_playing = False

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

def extract_audio(video_path, output_audio_path):
    # Ensure paths are formatted correctly for Windows
    video_path = os.path.abspath(video_path)
    output_audio_path = os.path.abspath(output_audio_path)
    command = [
        "ffmpeg",
        "-y",
        "-i", video_path,
        "-vn",  # No video
        "-acodec", "pcm_s16le",
        "-ar", "22050",
        output_audio_path
    ]
    try:
        subprocess.run(command, check=True)  # Ensures error is raised if FFmpeg fails
        #print(f"Audio extracted successfully: {output_audio_path}")
    except subprocess.CalledProcessError as e:
        print(f"Error extracting audio: {e}")
        
# Audio embedding model
class AudioEmbeddingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        vggish = models.vgg16(pretrained=True)
        self.feature_extractor = torch.nn.Sequential(*list(vggish.children())[:-1])  # Remove last layer

    def forward(self, waveform):
        mel_spec = torchaudio.transforms.MelSpectrogram(sample_rate=22050, n_fft=1024, hop_length=512, n_mels=128)(waveform)
        mel_spec = mel_spec.unsqueeze(0).repeat(1, 3, 1, 1)  # Convert to 3 channels
        return self.feature_extractor(mel_spec)

# Initialize the audio model
audio_model = AudioEmbeddingModel().to(device).eval()

# Function to extract audio embeddings
def get_audio_embedding(audio_path):
    waveform, _ = torchaudio.load(audio_path)
    waveform = waveform.mean(dim=0).unsqueeze(0).to(device)  # Convert stereo to mono
    with torch.no_grad():
        embedding = audio_model(waveform)
    return embedding.cpu().numpy().flatten()

def process_and_match_emotions(TEST_PATH, AUDIO_TEST_PATH, emotions, cross_modal_embeddings):
    global best_audio_path_wav
    def extract_video_embeddings():
        test_embeddings = {}
        for emotion in emotions:
            video_path = os.path.join(TEST_PATH, f"{emotion}.mp4")
            if os.path.exists(video_path):
                print(f"Extracting embedding for {emotion}...")
                test_embeddings[emotion] = extract_image_embedding_from_video(video_path)
        return test_embeddings

    def compute_image_similarity(test_video_embeddings):
        scores = {}
        for class_name, subclasses in cross_modal_embeddings.items():
            scores[class_name] = {}
            for emotion in emotions:
                max_sim = 0
                for subclass_name, embeddings in subclasses.items():
                    if "image_embeddings" in embeddings and len(embeddings["image_embeddings"]) > 0:
                        mean_embedding = embeddings["image_embeddings"]
                        if emotion in test_video_embeddings and len(test_video_embeddings[emotion]) > 0:
                            sim = cosine_similarity(
                                [test_video_embeddings[emotion]], [mean_embedding]
                            )[0][0]
                            max_sim = max(max_sim, sim)
                scores[class_name][emotion] = max_sim
        return scores

    def find_best_matching_class(similarity_scores):
        match_scores = {class_name: 0 for class_name in similarity_scores}
        for emotion in emotions:
            max_sim = 0
            best_class = None
            for class_name, scores in similarity_scores.items():
                if scores[emotion] > max_sim:
                    max_sim = scores[emotion]
                    best_class = class_name
            if best_class:
                match_scores[best_class] += 1
        return max(match_scores, key=match_scores.get), match_scores

    def get_class_audio_embeddings(max_matching_class):
        selected_embeddings = {}
        if max_matching_class:
            print(f"\nExtracting audio embeddings for the matched class: {max_matching_class}")
            matched_subclasses = cross_modal_embeddings[max_matching_class]
            for emotion in emotions:
                if emotion in matched_subclasses:
                    audio_embedding = matched_subclasses[emotion].get("audio_embeddings", [])
                    selected_embeddings[emotion] = audio_embedding if len(audio_embedding) > 0 else None
                else:
                    selected_embeddings[emotion] = None
        return selected_embeddings

    def extract_audio_test_embeddings():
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
                        extract_audio(emotion_path, audio_path)
                        if os.path.exists(audio_path):
                            audio_embedding = get_audio_embedding(audio_path)
                            audio_test_embeddings[class_name][emotion] = audio_embedding
                        else:
                            print(f"Failed to extract audio for {emotion} in class {class_name}.")
                    else:
                        print(f"Video file for {emotion} not found in class {class_name}.")
        return audio_test_embeddings

    def compute_audio_similarity(selected_audio_embeddings, audio_test_embeddings):
        def compute_similarity(embedding1, embedding2):
            return cosine_similarity(
                np.array(embedding1).reshape(1, -1),
                np.array(embedding2).reshape(1, -1)
            )[0][0]

        similarity_scores = {class_name: {} for class_name in audio_test_embeddings}
        class_scores = {class_name: 0 for class_name in audio_test_embeddings}

        for emotion in emotions:
            max_similarity = -1
            best_class = None
            for class_name, embeddings in audio_test_embeddings.items():
                if (emotion in embeddings and
                    selected_audio_embeddings.get(emotion) is not None and
                    embeddings[emotion] is not None):
                    similarity = compute_similarity(selected_audio_embeddings[emotion], embeddings[emotion])
                    similarity_scores[class_name][emotion] = similarity
                    if similarity > max_similarity:
                        max_similarity = similarity
                        best_class = class_name
                else:
                    similarity_scores[class_name][emotion] = None
            if best_class:
                class_scores[best_class] += 1

        return max(class_scores, key=class_scores.get), class_scores

    # Main processing pipeline
    test_video_embeddings = extract_video_embeddings()
    image_similarity_scores = compute_image_similarity(test_video_embeddings)
    max_matching_class, match_scores = find_best_matching_class(image_similarity_scores)

    print(f"\nClass with the most emotion matches: {max_matching_class} (Matched emotions: {match_scores[max_matching_class]})")
    selected_audio_embeddings = get_class_audio_embeddings(max_matching_class)
    audio_test_embeddings = extract_audio_test_embeddings()
    optimal_class, audio_match_scores = compute_audio_similarity(selected_audio_embeddings, audio_test_embeddings)
    
    best_class_path = os.path.join(AUDIO_TEST_PATH, optimal_class)
    best_audio_path_wav = os.path.join(best_class_path, "Neutral_audio.wav")
    print(f"\nOptimal class match based on similarity: {optimal_class} (Matched emotions: {audio_match_scores[optimal_class]})")

    return optimal_class, max_matching_class

def play_original_audio():
    status_label.config(text="Playing original audio of the Test Actor")
    video_path = os.path.join(TEST_PATH, "Neutral.mp4")
    original_audio_path = os.path.join(TEST_PATH, "Neutral_audio.wav")
    extract_audio(video_path, original_audio_path)  # Re-extract in case it's not already there
    pygame.mixer.init()
    pygame.mixer.music.load(original_audio_path)
    pygame.mixer.music.play()

# GUI setup
root = tk.Tk()
root.title("VOICE OVER ARTIST SELECTION")
root.geometry("650x600")

title = tk.Label(root, text="VOICE OVER ARTIST SELECTION", font=("Helvetica", 16, "bold"))
title.pack(pady=10)

desc = tk.Label(root, text="Selection of the optimal dubbing artist for a video based on emotional alignment between the character and the available dubbing artist audios.", font=("Arial", 12))
desc.pack(pady=5)

frame1 = tk.Frame(root)
frame1.pack(pady=10)
tk.Label(frame1, text="Enter Path for Actor's Videos:").grid(row=0, column=0, sticky="w")
video_entry = tk.Entry(frame1, width=40)
video_entry.grid(row=0, column=1, padx=5)
tk.Button(frame1, text="Browse", command=browse_video).grid(row=0, column=2)

frame2 = tk.Frame(root)
frame2.pack(pady=10)
tk.Label(frame2, text="Enter Path for Dubbing Artist Audio Files:").grid(row=0, column=0, sticky="w")
audio_entry = tk.Entry(frame2, width=40)
audio_entry.grid(row=0, column=1, padx=5)
tk.Button(frame2, text="Browse", command=browse_audio).grid(row=0, column=2)

submit_button = tk.Button(root, text="Submit Details", command=submit_details, bg="#2196F3", fg="white", width=20)
submit_button.pack(pady=20)

status_label = tk.Label(root, text="", font=("Arial", 12))
status_label.pack()
result_label = tk.Label(root, text="", font=("Arial", 12, "bold"), fg="#2196F3")
result_label.pack()

# Frame to hold play buttons (do NOT pack it here)
play_buttons_frame = tk.Frame(root)

# Play only video
video_only_button = tk.Button(play_buttons_frame, text="Play Video", command=play_video_only, bg="#2196F3", fg="white", width=20)
video_only_button.grid(row=0, column=0, padx=5)

# Play original audio of test actor
original_audio_button = tk.Button(play_buttons_frame, text="Play Original Audio", command=play_original_audio, bg="#2196F3", fg="white", width=20)
original_audio_button.grid(row=0, column=1, padx=5)

# Play predicted artist's audio
predicted_audio_button = tk.Button(play_buttons_frame, text="Play Predicted Artist Audio", command=play_audio_only, bg="#2196F3", fg="white", width=25)
predicted_audio_button.grid(row=0, column=2, padx=5)

video_label = tk.Label(root)
video_label.pack(pady=10)

root.mainloop()

