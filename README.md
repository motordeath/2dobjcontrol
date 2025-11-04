🧠 2D Object Control using Hand Gestures
👋 Overview

This project is an interactive 2D canvas that allows you to control, move, rotate, and resize objects (circle, square, triangle) using real-time hand gestures tracked through a webcam.

It uses MediaPipe for hand-tracking and OpenCV for rendering the objects on screen.
This system mimics a “virtual touch interface” — a futuristic way to control on-screen shapes without a mouse or keyboard.

⚙️ Features

✅ Real-time hand detection using MediaPipe
✅ Gesture-based control:

Point (index finger) → Select & drag objects

Fist (no fingers) → Deselect or delete

Two hands apart/close → Zoom in/out (resize object)

Rotate hand → Rotate selected object
✅ Shape creation panel (circle, square, triangle)
✅ Trash bin to delete objects
✅ Smooth motion and gesture tracking with averaging
✅ Gesture history panel

🧩 Tech Stack
Component	Technology Used
Programming Language	Python
Computer Vision	OpenCV
Hand Tracking	MediaPipe
Data Structures	deque, NumPy
IDE/Editor	VS Code / PyCharm
🚀 How to Run the Project

1️⃣ Clone this repository:
git clone https://github.com/motordeath/2dobjcontrol.git
cd 2dobjcontrol

2️⃣ Create a virtual environment (recommended):
python -m venv myenv

3️⃣ Activate it:

Windows:

myenv\Scripts\activate


Mac/Linux:

source myenv/bin/activate

4️⃣ Install required packages:
pip install opencv-python mediapipe numpy

5️⃣ Run the program:
python test1.py

🧠 How to Use
Gesture	Action
🖐️ Open Hand	Idle Mode
☝️ Index Finger	Select / Drag / Create
✊ Fist	Deselect / Delete
✋✋ Two Hands Apart	Zoom In / Zoom Out
↻ Hand Rotation	Rotate Selected Object

Press q anytime to quit.

📂 Project Structure
2dobjcontrol/
│
├── test1.py                # Main Python file (Holo Canvas)
├── myenv/                  # Virtual environment (ignored in Git)
├── .gitignore              # Ignore unnecessary files
└── README.md               # Project documentation

💡 Future Improvements

Add gesture-based shape color changes

Multi-object control with both hands

Save canvas state as an image

Integrate sound or feedback animations

👨‍💻 Author

Aditya Bhardwaj
📧 aditya.bdwj2005@gmail.com

💻 GitHub: motordeath

⭐ Support

If you like this project, please ⭐ star the repo on GitHub — it really motivates! 😊
