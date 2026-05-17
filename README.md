# Face Detection Attendance System

An AI-powered, web-based attendance system utilizing face detection and recognition. Built with Python, OpenCV, and Flask, this application allows for seamless employee registration and automated attendance tracking using just a webcam.

![Dashboard Preview](dashboard.png)

## Features

- **Live AI Recognition**: Real-time face detection and identification.
- **Easy Registration**: Web interface to capture employee photos and register them directly into the system.
- **Automated Attendance Logging**: Tracks daily attendance and saves records in CSV format automatically.
- **Interactive Dashboard**: View real-time stats such as total registered users and present employees for the day.
- **Robust Training**: Uses LBPH Face Recognizer for fast and reliable facial recognition.

## Setup & Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/alwaysprince05/Face-Detection-Attendance-System.git
   cd Face-Detection-Attendance-System
   ```

2. **Install dependencies**:
   Make sure you have Python installed, then run:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**:
   ```bash
   python app.py
   ```
   The application will be accessible at `http://127.0.0.1:8000`.

## How to Use

1. Navigate to the **Register** tab to add a new employee by providing their Name, ID, and capturing an image.
2. The model will automatically train on the new data.
3. Return to the **Dashboard (Home)** to start the live attendance system. As faces are recognized, attendance is logged automatically.
4. Go to the **Logs** tab to view the daily attendance records.

## Ownership

Developed and maintained by **alwaysprince05**.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
