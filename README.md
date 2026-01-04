# Facial Recognition Software

A simple facial recognition program that uses your webcam to detect and identify faces in real time.

## What it does

The program loads known faces from images and then uses your webcam to try and match faces it sees with the ones it knows. If it finds a match, it displays the name. If not, it shows "Unknown".

## Requirements

You need Python 3.7 or higher.

The main libraries used are:
- opencv-python for camera access
- face-recognition for the actual recognition
- numpy for array operations
- dlib (installed automatically with face-recognition)

Note: dlib might need cmake to install. If you get errors, you might need to install cmake first.

## Installation

First, install the requirements:

```
pip install -r requirements.txt
```

This might take a while, especially dlib.

## Setup

1. Create a folder called `known_faces` in the project directory (it should create automatically on first run)
2. Add images of people you want to recognize. Name them like `person_name.jpg` or `person_name.png`. Make sure there's only one face per image and it's clearly visible.
3. Run the program

## Usage

Just run:

```
python face_recognition_app.py
```

The program will open your webcam and start detecting faces. Press 'q' to quit.

## How it works

The program loads all images from the known_faces folder and creates encodings for each face. When you run it, it continuously captures frames from your webcam, detects faces, and compares them to the known encodings. If there's a close match, it shows the name.

## Notes

The recognition accuracy depends on the quality of the images you provide. Better lighting and clearer images work better. The program works in real time but might slow down if there are many faces or many known faces to compare against.

