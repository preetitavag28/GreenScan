<p align="center">
  <img src="greenscan-banner.png" width="100%" alt="GreenScan - AI Powered Plant Identification"/>
</p>
# 🌿 GreenScan – Plant Identification Using Leaf Images

GreenScan is a deep-learning-based plant identification application that analyzes leaf images to identify plant species. It uses Python, Flask, and TensorFlow/Keras to provide an image-based plant identification experience through a web interface.

## ✨ Features

- 🌱 Identify plant species using leaf images
- 📷 Upload leaf images through a web interface
- 🧠 Deep-learning models built with TensorFlow/Keras
- 🌐 Flask-based web application
- 🎨 User interface built with HTML and CSS

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Web Framework:** Flask
- **Machine Learning:** TensorFlow, Keras
- **Frontend:** HTML, CSS
- **Development:** Jupyter Notebook

## 📸 Application Screenshots

### Screenshot 1
![GreenScan Screenshot 1](static/Screenshot%201.png)

### Screenshot 2
![GreenScan Screenshot 2](static/Screenshot%202.png)

### Screenshot 3
![GreenScan Screenshot 3](static/Screenshot%203.png)

### Screenshot 4
![GreenScan Screenshot 4](static/Screenshot%204.png)

## 📂 Project Structure

```text
GreenScan/
│
├── app.py
├── testing.py
├── learn.ipynb
├── requirements.txt
│
├── crop (1).h5
├── crop_weights (1).h5
├── leaf.h5
├── leaf_weights.h5
│
├── static/
│   ├── CSS files
│   ├── Images
│   └── Screenshots
│
└── templates/
    ├── home_page.html
    ├── login_page.html
    ├── signup_page.html
    ├── upload.html
    └── prediction.html
```

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/preetitavag28/GreenScan.git
cd GreenScan
```

### 2. Install Git LFS

The trained `.h5` model files are stored using Git Large File Storage (LFS).

```bash
git lfs install
git lfs pull
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
python app.py
```

Open the local URL displayed in your terminal to access the application.

## 🧠 Machine Learning

GreenScan uses TensorFlow/Keras models saved in `.h5` format for leaf-image processing and plant identification.

The project explores the practical application of deep learning in image-based plant species identification.

## 👩‍💻 Developer

**Preeti Tavag**

- GitHub: [@preetitavag28](https://github.com/preetitavag28)
- LinkedIn: [Preeti Tavag](https://www.linkedin.com/in/preeti-tavag)

---

⭐ If you find this project interesting, feel free to explore the repository!
