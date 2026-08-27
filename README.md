# HR Employee Attrition Predictor

A machine learning web application built with Streamlit to predict employee attrition using Support Vector Machine (SVM) with SMOTE for handling class imbalance.

## 🎯 Project Overview

This application predicts whether an employee is likely to leave the company based on various HR metrics and employee characteristics. The model uses advanced machine learning techniques to provide accurate predictions that can help HR departments make informed decisions.

## 🔍 Features Used

The model considers the following employee attributes:

### Personal Information
- Age
- Gender
- Marital Status
- Distance From Home

### Job-Related Factors
- Department
- Job Role
- Job Level
- Job Involvement
- Job Satisfaction
- Business Travel Frequency
- Overtime Requirements

### Compensation & Benefits
- Monthly Income
- Hourly Rate
- Daily Rate
- Monthly Rate
- Percent Salary Hike
- Stock Option Level

### Work Experience
- Total Working Years
- Years at Company
- Years in Current Role
- Years Since Last Promotion
- Years with Current Manager
- Number of Companies Worked

### Performance & Development
- Performance Rating
- Training Times Last Year
- Education Level
- Education Field

### Work Environment
- Environment Satisfaction
- Work Life Balance
- Relationship Satisfaction

## 🧠 How the Model Works

1. **Data Preprocessing**: All categorical variables are label-encoded to numerical format
2. **Feature Scaling**: StandardScaler is applied to normalize all features
3. **Class Balancing**: SMOTE (Synthetic Minority Oversampling Technique) handles class imbalance
4. **Model Training**: Support Vector Machine with RBF kernel and hyperparameter tuning
5. **Prediction**: Returns probability scores and binary classification (Stay/Leave)

## 📁 Project Structure

```
project/
│── app.py                          # Main Streamlit application
│── model.pkl                       # Trained SVM model
│── scaler.pkl                      # Fitted StandardScaler
│── requirements.txt                # Python dependencies
│── README.md                       # Project documentation
│── data/
│     ├── train.csv                # Training dataset
│     └── test.csv                 # Test dataset (optional)
└── notebooks/
      └── model_training.ipynb     # Original training notebook
```

## 🚀 Installation & Setup

### Prerequisites
- Python 3.7 or higher
- pip package manager

### Step 1: Clone or Download the Project
```bash
git clone <repository-url>
cd CI_project
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Ensure Model Files Exist
Make sure `model.pkl` and `scaler.pkl` are in the project root directory.

### Step 4: Run the Application
```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`

## 💻 Usage

### Single Employee Prediction
1. Select "Single Employee Prediction" from the sidebar
2. Fill in all employee details in the form
3. Click "Predict Attrition" to get results
4. View the risk level and probability breakdown

### Batch Prediction
1. Select "Batch Prediction (CSV Upload)" from the sidebar
2. Upload a CSV file with employee data
3. View predictions for all employees
4. Download results as CSV

### CSV Format for Batch Prediction
Your CSV should include these columns (excluding 'Attrition'):
- Age, BusinessTravel, DailyRate, Department, DistanceFromHome
- Education, EducationField, EnvironmentSatisfaction, Gender
- HourlyRate, JobInvolvement, JobLevel, JobRole, JobSatisfaction
- MaritalStatus, MonthlyIncome, MonthlyRate, NumCompaniesWorked
- OverTime, PercentSalaryHike, PerformanceRating, RelationshipSatisfaction
- StockOptionLevel, TotalWorkingYears, TrainingTimesLastYear
- WorkLifeBalance, YearsAtCompany, YearsInCurrentRole
- YearsSinceLastPromotion, YearsWithCurrManager

## 🌐 Deployment on Streamlit Cloud

### Step 1: Prepare Your Repository
1. Push your code to GitHub
2. Ensure all files are in the repository root
3. Verify `requirements.txt` is present

### Step 2: Deploy on Streamlit Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io)
2. Sign in with GitHub
3. Click "New app"
4. Select your repository and branch
5. Set main file path to `app.py`
6. Click "Deploy"

### Step 3: Access Your App
Your app will be available at: `https://[your-app-name].streamlit.app`

## 📊 Model Performance

- **Algorithm**: Support Vector Machine (SVM) with RBF kernel
- **Accuracy**: ~83.7% on test data
- **Class Balancing**: SMOTE applied to handle imbalanced dataset
- **Hyperparameters**: Optimized using GridSearchCV
  - C: 1
  - Gamma: 0.01
  - Kernel: RBF

## 🔧 Technical Details

### Dependencies
- **Streamlit**: Web application framework
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computing
- **Scikit-learn**: Machine learning library
- **Joblib**: Model serialization
- **Imbalanced-learn**: SMOTE implementation

### Model Training Process
1. Data loading and exploration
2. Label encoding of categorical variables
3. Train-test split (80-20)
4. SMOTE application for class balancing
5. Feature scaling with StandardScaler
6. SVM training with hyperparameter tuning
7. Model evaluation and validation
8. Model and scaler serialization

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 📞 Support

For questions or issues, please:
1. Check the documentation
2. Review existing issues
3. Create a new issue with detailed description

## 🎉 Acknowledgments

- Dataset: IBM HR Analytics Employee Attrition & Performance
- Built with Streamlit framework
- Machine learning powered by scikit-learn