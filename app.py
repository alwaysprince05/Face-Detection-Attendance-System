import cv2
import pickle
import numpy as np
import os
import csv
from datetime import datetime, date
from flask import Flask, render_template, Response, request, jsonify

app = Flask(__name__)

# --- Global State ---
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
recognizer = cv2.face.LBPHFaceRecognizer_create()
user_dict = {}  # { int_id: {"name": str, "emp_id": str} }
marked_today = set()
camera = None

def load_model():
    global user_dict, recognizer
    if os.path.exists('trainer.yml') and os.path.exists('users.pkl'):
        try:
            recognizer.read('trainer.yml')
            with open('users.pkl', 'rb') as f:
                user_dict = pickle.load(f)
            print(f"Loaded model with {len(user_dict)} users.")
        except Exception as e:
            print("Error loading model:", e)

def save_model(faces, ids):
    global user_dict, recognizer
    if len(faces) > 0:
        recognizer.train(faces, np.array(ids))
        recognizer.write('trainer.yml')
        with open('users.pkl', 'wb') as f:
            pickle.dump(user_dict, f)
        print("Model trained and saved successfully.")

load_model()

def get_camera():
    global camera
    if camera is None:
        camera = cv2.VideoCapture(0)
    return camera

def get_attendance_file():
    return f"attendance_{date.today().isoformat()}.csv"

def init_attendance_csv():
    global marked_today
    file = get_attendance_file()
    
    # If the date changed, we need to clear memory for the new day
    current_date = date.today().isoformat()
    if not hasattr(init_attendance_csv, "last_date") or init_attendance_csv.last_date != current_date:
        marked_today = set()
        init_attendance_csv.last_date = current_date

    if not os.path.exists(file):
        with open(file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Name", "ID", "Time"])
    else:
        # Load already marked today
        with open(file, "r") as f:
            reader = csv.reader(f)
            next(reader, None) # skip header
            for row in reader:
                if len(row) >= 2:
                    marked_today.add(f"{row[0]}_{row[1]}")

init_attendance_csv()

def mark_attendance(name, emp_id):
    global marked_today
    key = f"{name}_{emp_id}"
    
    file = get_attendance_file()
    if not os.path.exists(file):
        init_attendance_csv()
        
    if key not in marked_today:
        time_str = datetime.now().strftime("%H:%M:%S")
        with open(file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([name, emp_id, time_str])
        marked_today.add(key)
        return True
    return False

latest_frame = None

def gen_frames():
    global user_dict, recognizer, latest_frame
    cap = get_camera()

    while True:
        success, frame = cap.read()
        if not success:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))
        display = frame.copy()

        ih, iw = display.shape[:2]
        cv2.rectangle(display, (0, 0), (iw, 40), (20, 20, 20), -1)
        cv2.putText(display, f"AI Recognition  |  {datetime.now().strftime('%H:%M:%S')}", (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 1)

        for (x, y, w, h) in faces:
            name_label = "Unknown"
            color = (0, 0, 255)

            if len(user_dict) > 0:
                id_, confidence = recognizer.predict(gray[y:y+h, x:x+w])
                if confidence < 150 and id_ in user_dict:
                    user = user_dict[id_]
                    name_label = f"{user['name']} ({user['emp_id']})"
                    color = (0, 255, 100)
                    mark_attendance(user['name'], user['emp_id'])

            cv2.rectangle(display, (x, y), (x+w, y+h), color, 2)
            cv2.rectangle(display, (x, y+h), (x+w, y+h+30), color, cv2.FILLED)
            cv2.putText(display, name_label, (x + 5, y+h + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Save latest raw frame for snapshots
        latest_frame = frame.copy()

        ret, buffer = cv2.imencode('.jpg', display)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# --- Routes ---

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/register')
def register():
    return render_template('register.html')

@app.route('/logs')
def logs_page():
    return render_template('logs.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/snapshot')
def api_snapshot():
    global latest_frame
    if latest_frame is None:
        return "Camera error", 500
    ret, buffer = cv2.imencode('.jpg', latest_frame)
    return Response(buffer.tobytes(), mimetype='image/jpeg')

@app.route('/api/stats')
def api_stats():
    global user_dict, marked_today
    return jsonify({
        "total_users": len(user_dict),
        "present_today": len(marked_today)
    })

@app.route('/api/logs')
def api_logs():
    file = get_attendance_file()
    logs = []
    if os.path.exists(file):
        with open(file, "r") as f:
            reader = csv.reader(f)
            next(reader, None)  # skip header
            for row in reader:
                if len(row) >= 3:
                    logs.append({"name": row[0], "emp_id": row[1], "time": row[2]})
    return jsonify(logs)

@app.route('/api/register', methods=['POST'])
def api_register():
    global user_dict
    name = request.form.get('name', '').strip()
    emp_id = request.form.get('emp_id', '').strip()
    image_file = request.files.get('image')

    if not name or not emp_id or not image_file:
        return jsonify({"error": "Missing parameters"}), 400

    # Find if emp_id already exists to prevent duplicates and add more training data to them
    existing_id = None
    for k, v in user_dict.items():
        if v['emp_id'] == emp_id:
            existing_id = k
            break
            
    if existing_id is not None:
        int_id = existing_id
        user_dict[int_id]["name"] = name  # Update name if changed
    else:
        int_id = len(user_dict) + 1
        user_dict[int_id] = {"name": name, "emp_id": emp_id}

    folder_name = f"{int_id}_{name}_{emp_id}"
    save_dir = os.path.join('dataset', folder_name)
    os.makedirs(save_dir, exist_ok=True)
    
    import time
    img_name = f"snapshot_{int(time.time())}.jpg"
    img_path = os.path.join(save_dir, img_name)
    image_file.save(img_path)

    # Retrain model
    faces = []
    ids = []
    
    dataset_dir = 'dataset'
    for folder in os.listdir(dataset_dir):
        folder_path = os.path.join(dataset_dir, folder)
        if not os.path.isdir(folder_path): continue
        try:
            curr_id = int(folder.split('_')[0])
            for img_name in os.listdir(folder_path):
                file_path = os.path.join(folder_path, img_name)
                img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    # Detect face to train exactly on the face region
                    detected = face_cascade.detectMultiScale(img, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))
                    
                    for (x, y, w, h) in detected:
                        faces.append(img[y:y+h, x:x+w])
                        ids.append(curr_id)
                        
                    # Absolute Fallback: Use center crop of the image if detection still failed
                    if len(detected) == 0:
                        ih, iw = img.shape[:2]
                        # Assume center 50% is the face
                        cx, cy = iw//2, ih//2
                        crop_size = min(iw, ih) // 2
                        x, y = cx - crop_size//2, cy - crop_size//2
                        faces.append(img[y:y+crop_size, x:x+crop_size])
                        ids.append(curr_id)
        except Exception as e:
            print("Skipping folder", folder, e)

    if len(faces) == 0:
        return jsonify({"error": "No face detected in the snapshot."}), 400

    save_model(faces, ids)
    return jsonify({"success": True, "message": "User registered and model trained successfully!"})

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=8000, debug=True)
