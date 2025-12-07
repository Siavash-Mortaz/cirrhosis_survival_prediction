# Cirrhosis Survival Prediction

A machine learning project for predicting patient survival in cirrhosis cases using multiple classification algorithms. This project compares the performance of Support Vector Machine (SVM), K-Nearest Neighbors (KNN), Random Forest Classifier (RFC), and Logistic Regression models.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Documentation](#documentation)
- [Installation](#installation)
- [Usage](#usage)
- [Models](#models)
- [Results](#results)
- [Technologies Used](#technologies-used)
- [Contributing](#contributing)
- [License](#license)

## 🎯 Overview

This project aims to predict patient survival status (Death or Censored) based on various clinical and laboratory features. The dataset contains information about patients with cirrhosis, including demographic data, medical history, and laboratory test results.

![Model Comparison](images/model_comparison.png)
*Model Performance Comparison - All tuned models*

## ✨ Features

- **Data Preprocessing**: Handles missing values, categorical encoding, and feature scaling
- **Multiple ML Models**: Implements and compares 4 different classification algorithms
- **Hyperparameter Tuning**: Grid search optimization for each model
- **Performance Comparison**: Visual comparison of model accuracies
- **Scalable Architecture**: Modular code structure for easy extension

## 📁 Project Structure

```
cirrhosis_survival_prediction/
│
├── src/                        # Source code
│   ├── __init__.py
│   ├── data_preprocessing.py  # Data loading and preprocessing
│   ├── models.py              # ML model definitions
│   └── train.py               # Main training script
│
├── dataset/                    # Dataset directory
│   └── cirrhosis.csv          # Main dataset
│
├── notebooks/                  # Jupyter notebooks
│   └── Death_Prediction.ipynb # Original notebook
│
├── models/                     # Saved models (generated)
│
├── results/                    # Results and visualizations (generated)
│
├── images/                     # Project images and visualizations
│   └── model_comparison.png   # Model comparison chart
│
├── docs/                       # Documentation
│   ├── Report.pdf
│   └── Presentation.pdf
│
├── main.py                     # Main entry point
├── requirements.txt           # Python dependencies
├── .gitignore                 # Git ignore file
├── LICENSE                    # License file
└── README.md                  # Project documentation
```

## 📊 Dataset

The dataset contains information about patients with cirrhosis, including:

- **Demographic Features**: Age, Sex
- **Clinical Features**: Ascites, Hepatomegaly, Spiders, Edema, Stage
- **Laboratory Values**: Bilirubin, Cholesterol, Albumin, Copper, Alk_Phos, SGOT, Tryglicerides, Platelets, Prothrombin
- **Treatment**: Drug type
- **Target Variable**: Status (D = Death, C/CL = Censored)

### Dataset Source

The dataset can be downloaded from the UCI Machine Learning Repository:
- **Download Link**: [Cirrhosis Patient Survival Prediction Dataset](https://archive.ics.uci.edu/static/public/878/cirrhosis+patient+survival+prediction+dataset-1.zip)

After downloading, extract the `cirrhosis.csv` file and place it in the `dataset/` directory.

### Dataset Statistics
- Total samples: 418
- Features: 20
- Target: Binary classification (Death vs. Censored)

## 📚 Documentation

For detailed information about this project, please refer to the following documents:

- **[Report.pdf](docs/Report.pdf)**: Comprehensive project report covering methodology, analysis, and results
- **[Presentation.pdf](docs/Presentation.pdf)**: Project presentation slides

These documents provide in-depth insights into:
- Problem statement and objectives
- Data analysis and preprocessing techniques
- Model selection and hyperparameter tuning
- Results interpretation and conclusions
- Future work and recommendations

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. Clone the repository:
```bash
git clone https://github.com/Siavash-Mortaz/cirrhosis_survival_prediction.git
cd cirrhosis_survival_prediction
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv

# On Windows
venv\Scripts\activate

# On macOS/Linux
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## 💻 Usage

### Running the Training Script

To train all models and compare their performance:

```bash
python main.py
```

Alternatively, you can run the training module directly:

```bash
python -m src.train
```

This will:
1. Load and preprocess the data
2. Split into training and testing sets
3. Scale the features
4. Train all models (with and without scaling, and tuned versions)
5. Evaluate and compare model performance
6. Generate a comparison visualization

### Using Jupyter Notebook

To run the original notebook:

```bash
jupyter notebook notebooks/Death_Prediction.ipynb
```

### Using Individual Modules

You can also import and use individual modules:

```python
from src.data_preprocessing import load_data, preprocess_data, split_features_target
from src.models import get_tuned_lr_model

# Load and preprocess data
df = load_data('dataset/cirrhosis.csv')
df = preprocess_data(df)
X, y = split_features_target(df)

# Train a model
model = get_tuned_lr_model()
model.fit(X_train, y_train)
score = model.score(X_test, y_test)
```

## 🤖 Models

The project implements and compares four machine learning algorithms:

### 1. Support Vector Machine (SVM)
- **Best Parameters**: C=10, gamma='scale', kernel='linear'
- **Accuracy**: ~83.93%

### 2. K-Nearest Neighbors (KNN)
- **Best Parameters**: algorithm='ball_tree', n_neighbors=5, p=5, weights='distance'
- **Accuracy**: ~78.57%

### 3. Random Forest Classifier (RFC)
- **Best Parameters**: max_depth=30, min_samples_leaf=4, min_samples_split=20, n_estimators=200
- **Accuracy**: ~82.14%

### 4. Logistic Regression
- **Best Parameters**: C=10, max_iter=100, penalty='l1', solver='liblinear'
- **Accuracy**: ~85.71% ⭐ (Best Model)

## 📈 Results

### Model Performance Comparison

| Model | Accuracy (Tuned) |
|-------|------------------|
| Logistic Regression | **85.71%** |
| Random Forest | 82.14% |
| SVM | 83.93% |
| KNN | 78.57% |

### Visualizations

The main model comparison chart is shown in the [Overview](#-overview) section above.

**Additional visualizations you can add from your report/presentation:**
- Individual model accuracy comparisons (with/without scaling, tuned)
- Data distribution plots
- Feature importance visualizations
- Confusion matrices
- ROC curves
- Data preprocessing pipeline diagram
- Model architecture/workflow diagrams

To add images to your README:
1. Export images from your report/presentation as PNG or JPG files
2. Place them in the `images/` directory
3. Reference them in the README using: `![Description](images/filename.png)`

You can also find generated charts in the `results/` directory showing the impact of scaling and hyperparameter tuning for each algorithm.

### Key Findings

- **Feature scaling** significantly improves model performance for SVM, KNN, and Logistic Regression
- **Logistic Regression** achieved the highest accuracy after hyperparameter tuning
- **Random Forest** shows consistent performance with or without scaling
- All models benefit from hyperparameter tuning

## 🛠️ Technologies Used

- **Python 3.8+**: Programming language
- **pandas**: Data manipulation and analysis
- **scikit-learn**: Machine learning algorithms and utilities
- **matplotlib**: Data visualization
- **numpy**: Numerical computations
- **Jupyter**: Interactive development environment

## 📝 Data Preprocessing Steps

1. **Missing Value Handling**: Removed rows with missing values
2. **Categorical Encoding**: One-hot encoding for categorical variables
3. **Feature Scaling**: Normalized numerical features using MinMaxScaler
4. **Feature Engineering**: 
   - Converted Age from days to years
   - Scaled laboratory values for better numerical stability

## 🔬 Methodology

1. **Data Exploration**: Analyzed dataset structure and missing values
2. **Preprocessing**: Cleaned and transformed the data
3. **Model Selection**: Chose 4 diverse classification algorithms
4. **Hyperparameter Tuning**: Used GridSearchCV for optimization
5. **Evaluation**: Compared models using accuracy metric
6. **Visualization**: Created comparison charts

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 👤 Author

- GitHub: [@Siavash-Mortaz](https://github.com/Siavash-Mortaz)
- Project: [cirrhosis_survival_prediction](https://github.com/Siavash-Mortaz/cirrhosis_survival_prediction)

This project was developed as part of the **Applied Artificial Intelligence** module for the **MSc in Artificial Intelligence** program at **Sheffield Hallam University**, where it received a **distinction** grade.

## 🙏 Acknowledgments

- **Dr. Maria Luisa Davila Garcia** - Course instructor for Applied Artificial Intelligence at Sheffield Hallam University
- **Sheffield Hallam University** - For providing the academic framework and resources
- **Dataset Source**: [UCI Machine Learning Repository - Cirrhosis Patient Survival Prediction Dataset](https://archive.ics.uci.edu/ml/datasets/Cirrhosis+Patient+Survival+Prediction+Dataset)
- scikit-learn documentation
- Python community for excellent libraries and resources

---

**Note**: This project is for educational and research purposes. Always consult with medical professionals for real-world medical decisions.

