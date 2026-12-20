# 🧠 Brain Tumor Detection Using Federated Learning & Explainable AI

A privacy-preserving brain tumor MRI classification system that combines **Federated Learning (FL)** and **Explainable Artificial Intelligence (XAI)** to support intelligent medical image analysis.

The system uses a ResNet-18 deep learning architecture and Federated Averaging (FedAvg) to simulate collaborative model training across multiple hospital clients without directly sharing patient MRI data.

## 🚀 Key Features

- **Brain Tumor Classification:** Classifies MRI images into four categories.
- **Federated Learning:** Simulates distributed training across multiple hospital clients using FedAvg.
- **ResNet-18:** Uses a pretrained ResNet-18 architecture for image classification.
- **Explainable AI:** Integrates Grad-CAM and SHAP for model interpretability.
- **Flask Web Application:** Provides a web interface for interacting with the system.
- **Docker Support:** Includes Docker configuration for containerized deployment.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch, ResNet-18 |
| Federated Learning | Flower, FedAvg |
| Explainable AI | Grad-CAM, SHAP |
| Web Framework | Flask |
| Image Processing | OpenCV |
| Deployment | Docker |

## 🧠 Model Information

- Architecture: ResNet-18 (pretrained on ImageNet)
- Task: Four-class brain tumor MRI classification
- Federated Learning Strategy: Federated Averaging (FedAvg)
- Classes:
  - Glioma
  - Meningioma
  - No Tumor
  - Pituitary

## 📂 Project Structure

```text
Brain-Tumor-FL/
│
├── templates/             # Flask HTML templates
├── app.py                 # Flask application
├── model.py               # ResNet-18 architecture
├── train_utils.py         # Training and evaluation utilities
├── split_data.py          # Dataset distribution
├── client.py              # Federated learning clients
├── server.py              # Central aggregation server
├── explain.py             # Explainable AI implementation
├── evaluate_model.py      # Model evaluation
├── plot_results.py        # Results visualization
├── Dockerfile             # Docker configuration
├── docker-compose.yml     # Docker Compose configuration
├── requirements.txt       # Python dependencies
└── requirements-docker.txt
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Palakpreet-301/Brain-Tumor-FL.git
cd Brain-Tumor-FL
```

### 2. Create a virtual environment

Python 3.11 is recommended.

**Windows:**
```bash
py -3.11 -m venv venv
venv\Scripts\activate
```

**Mac/Linux:**
```bash
python3.11 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the dataset

Download the Brain Tumor MRI Dataset from Kaggle:

https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

Extract the dataset into the `data/` directory.

Expected structure:

```text
data/
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
│
└── Testing/
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/
```

### 5. Split the dataset

```bash
python split_data.py
```

This prepares the dataset for distribution among the federated learning clients.

### 6. Run Federated Learning

Open four separate terminals and activate the virtual environment in each.

**Terminal 1 – Start the server:**

```bash
python server.py
```

**Terminals 2, 3 and 4 – Start the clients:**

```bash
python client.py 0
python client.py 1
python client.py 2
```

## 🔍 Explainable AI (XAI)

The project incorporates explainability techniques to make model predictions more interpretable:

- **Grad-CAM:** Generates visual explanations highlighting image regions relevant to model predictions.
- **SHAP:** Helps interpret the contribution of image features to model predictions.

## 🐳 Docker Support

The repository includes:
- Dockerfile
- Docker Compose configuration
- Docker-specific dependencies

These files support containerized execution of the application.

## 🎯 Project Objective

To explore privacy-preserving collaborative deep learning for medical image classification while improving model transparency through Explainable AI techniques.

## 👩‍💻 Author

**Palakpreet Kaur**

B.Tech – Computer Science Engineering (AI & ML)

GitHub: [Palakpreet-301](https://github.com/Palakpreet-301)

---

⭐ If you find this project interesting, consider giving the repository a star!
