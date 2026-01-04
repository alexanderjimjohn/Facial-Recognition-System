import cv2
import face_recognition
import numpy as np
import os

class FaceRecognition:
    def __init__(self):
        self.known_face_encodings = []
        self.known_face_names = []
        self.load_known_faces()
    
    def load_known_faces(self):
        """Load known faces from images folder"""
        images_folder = "known_faces"
        if not os.path.exists(images_folder):
            os.makedirs(images_folder)
            print(f"Created {images_folder} folder. Add images there with names like 'person_name.jpg'")
            return
        
        for filename in os.listdir(images_folder):
            if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                image_path = os.path.join(images_folder, filename)
                image = face_recognition.load_image_file(image_path)
                encodings = face_recognition.face_encodings(image)
                
                if len(encodings) > 0:
                    self.known_face_encodings.append(encodings[0])
                    name = os.path.splitext(filename)[0]
                    self.known_face_names.append(name)
                    print(f"Loaded: {name}")
                else:
                    print(f"No face found in {filename}")
    
    def recognize_faces(self, frame):
        """Recognize faces in a frame"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb_frame)
        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
        
        names = []
        for face_encoding in face_encodings:
            matches = face_recognition.compare_faces(self.known_face_encodings, face_encoding)
            name = "Unknown"
            
            face_distances = face_recognition.face_distance(self.known_face_encodings, face_encoding)
            if len(face_distances) > 0:
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    name = self.known_face_names[best_match_index]
            
            names.append(name)
        
        return face_locations, names
    
    def draw_results(self, frame, face_locations, names):
        """Draw bounding boxes and names on frame"""
        for (top, right, bottom, left), name in zip(face_locations, names):
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 255, 0), cv2.FILLED)
            font = cv2.FONT_HERSHEY_DUPLEX
            cv2.putText(frame, name, (left + 6, bottom - 6), font, 0.6, (255, 255, 255), 1)
        return frame

def main():
    print("Starting facial recognition...")
    face_rec = FaceRecognition()
    
    if len(face_rec.known_face_encodings) == 0:
        print("\nNo known faces loaded. Please add images to 'known_faces' folder.")
        print("Format: person_name.jpg")
        return
    
    video_capture = cv2.VideoCapture(0)
    
    if not video_capture.isOpened():
        print("Error: Could not open webcam")
        return
    
    print("\nPress 'q' to quit")
    
    while True:
        ret, frame = video_capture.read()
        if not ret:
            break
        
        face_locations, names = face_rec.recognize_faces(frame)
        frame = face_rec.draw_results(frame, face_locations, names)
        
        cv2.imshow('Facial Recognition', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    video_capture.release()
    cv2.destroyAllWindows()
    print("Stopped")

if __name__ == "__main__":
    main()

