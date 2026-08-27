import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
import io

# Page configuration
st.set_page_config(
    page_title="HR Employee Attrition Predictor",
    page_icon="👥",
    layout="wide"
)

# Load model and scaler
@st.cache_resource
def load_model():
    try:
        model = joblib.load("model.pkl")
        scaler = joblib.load("scaler.pkl")
        return model, scaler
    except FileNotFoundError:
        st.error("Model files not found. Please ensure model.pkl and scaler.pkl are in the project directory.")
        return None, None

# Feature preprocessing function
def preprocess_features(df):
    """Preprocess features to match training data format"""
    # Create a copy to avoid modifying original data
    df_processed = df.copy()
    
    # Label encode categorical columns
    le = LabelEncoder()
    categorical_columns = df_processed.select_dtypes(include=['object']).columns
    
    for col in categorical_columns:
        df_processed[col] = le.fit_transform(df_processed[col].astype(str))
    
    return df_processed

# Prediction function
def make_prediction(model, scaler, features):
    """Make prediction using the trained model"""
    try:
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Make prediction
        prediction = model.predict(features_scaled)
        prediction_proba = model.predict_proba(features_scaled)
        
        return prediction, prediction_proba
    except Exception as e:
        st.error(f"Error making prediction: {str(e)}")
        return None, None

# Main app
def main():
    st.title("👥 HR Employee Attrition Predictor")
    st.markdown("### Predict employee attrition using machine learning")
    
    # Load model
    model, scaler = load_model()
    
    if model is None or scaler is None:
        st.stop()
    
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    option = st.sidebar.selectbox(
        "Choose prediction method:",
        ["Single Employee Prediction", "Batch Prediction (CSV Upload)"]
    )
    
    if option == "Single Employee Prediction":
        single_prediction(model, scaler)
    else:
        batch_prediction(model, scaler)

def single_prediction(model, scaler):
    """Handle single employee prediction"""
    st.header("Single Employee Prediction")
    
    # Create input form
    with st.form("employee_form"):
        st.subheader("Key Factors")
        col1, col2 = st.columns(2)
        
        with col1:
            stock_option_level = st.selectbox("Stock Option Level", 
                                            options=[0, 1, 2, 3],
                                            format_func=lambda x: ["None (0)", "Low (1)", "Medium (2)", "High (3)"][x],
                                            index=0, help="Employee stock option grant level")
            
            job_satisfaction = st.selectbox("Job Satisfaction", 
                                          options=[1, 2, 3, 4],
                                          format_func=lambda x: ["Very Low (1)", "Low (2)", "Medium (3)", "High (4)"][x-1],
                                          index=2, help="Employee's job satisfaction (1 low - 4 high)")
            
            job_involvement = st.selectbox("Job Involvement", 
                                         options=[1, 2, 3, 4],
                                         format_func=lambda x: ["Low (1)", "Medium (2)", "High (3)", "Very High (4)"][x-1],
                                         index=2, help="How involved the employee feels with work")
            
            monthly_income = st.number_input("Monthly Income (₹)", min_value=1000, max_value=200000, value=6500, 
                                           step=500, help="Monthly salary in rupees", placeholder="e.g., 25000")
        
        with col2:
            environment_satisfaction = st.selectbox("Environment Satisfaction", 
                                                  options=[1, 2, 3, 4],
                                                  format_func=lambda x: ["Very Low (1)", "Low (2)", "Medium (3)", "High (4)"][x-1],
                                                  index=2, help="Work environment satisfaction (1-4)")
            
            job_level = st.selectbox("Job Level", 
                                   options=[1, 2, 3, 4, 5],
                                   format_func=lambda x: ["Entry (1)", "Junior (2)", "Mid (3)", "Senior (4)", "Executive (5)"][x-1],
                                   index=1, help="Employee's job level in organization")
            
            work_life_balance = st.selectbox("Work-Life Balance", 
                                           options=[1, 2, 3, 4],
                                           format_func=lambda x: ["Bad (1)", "Good (2)", "Better (3)", "Best (4)"][x-1],
                                           index=2, help="Higher = better balance")
        
        # Additional features in expandable section
        with st.expander("Additional Features"):
            col3, col4, col5 = st.columns(3)
            
            with col3:
                age = st.number_input("Age", min_value=18, max_value=65, value=30)
                business_travel = st.selectbox("Business Travel", ["Non-Travel", "Travel_Rarely", "Travel_Frequently"])
                daily_rate = st.number_input("Daily Rate", min_value=100, max_value=5000, value=800, help="Pay per day")
                department = st.selectbox("Department", ["Human Resources", "Research & Development", "Sales"])
                distance_from_home = st.number_input("Distance From Home (km)", min_value=0, max_value=200, value=5)
                education = st.selectbox("Education Level", [1, 2, 3, 4, 5], index=2)
                education_field = st.selectbox("Education Field", 
                                             ["Human Resources", "Life Sciences", "Marketing", "Medical", "Other", "Technical Degree"])
                
            with col4:
                gender = st.selectbox("Gender", ["Male", "Female"])
                hourly_rate = st.number_input("Hourly Rate", min_value=15, max_value=200, value=65, placeholder="e.g., 65")
                job_role = st.selectbox("Job Role", 
                                      ["Healthcare Representative", "Human Resources", "Laboratory Technician", 
                                       "Manager", "Manufacturing Director", "Research Director", "Research Scientist", 
                                       "Sales Executive", "Sales Representative"])
                marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
                monthly_rate = st.number_input("Monthly Rate", min_value=1000, max_value=300000, value=15000)
                num_companies_worked = st.number_input("Companies Worked", min_value=0, max_value=20, value=2)
                over_time = st.selectbox("Over Time", ["No", "Yes"])
                
            with col5:
                percent_salary_hike = st.number_input("Salary Hike %", min_value=0, max_value=100, value=15)
                performance_rating = st.selectbox("Performance Rating", [3, 4], index=0)
                relationship_satisfaction = st.selectbox("Relationship Satisfaction", [1, 2, 3, 4], index=2)
                total_working_years = st.number_input("Total Working Years", min_value=0, max_value=50, value=10)
                training_times_last_year = st.selectbox("Training Times Last Year", [0, 1, 2, 3, 4, 5, 6], index=3)
                years_at_company = st.number_input("Years At Company", min_value=0, max_value=50, value=5)
                years_in_current_role = st.number_input("Years In Current Role", min_value=0, max_value=20, value=3)
                years_since_last_promotion = st.number_input("Years Since Last Promotion", min_value=0, max_value=15, value=2)
                years_with_curr_manager = st.number_input("Years With Current Manager", min_value=0, max_value=20, value=3)
        
        submitted = st.form_submit_button("Predict Attrition")
        
        if submitted:
            # Create feature dictionary
            features_dict = {
                'Age': age,
                'BusinessTravel': business_travel,
                'DailyRate': daily_rate,
                'Department': department,
                'DistanceFromHome': distance_from_home,
                'Education': education,
                'EducationField': education_field,
                'EmployeeCount': 1,  # Constant
                'EmployeeNumber': 1,  # Placeholder
                'EnvironmentSatisfaction': environment_satisfaction,
                'Gender': gender,
                'HourlyRate': hourly_rate,
                'JobInvolvement': job_involvement,
                'JobLevel': job_level,
                'JobRole': job_role,
                'JobSatisfaction': job_satisfaction,
                'MaritalStatus': marital_status,
                'MonthlyIncome': monthly_income,
                'MonthlyRate': monthly_rate,
                'NumCompaniesWorked': num_companies_worked,
                'Over18': 'Y',  # Constant
                'OverTime': over_time,
                'PercentSalaryHike': percent_salary_hike,
                'PerformanceRating': performance_rating,
                'RelationshipSatisfaction': relationship_satisfaction,
                'StandardHours': 80,  # Constant
                'StockOptionLevel': stock_option_level,
                'TotalWorkingYears': total_working_years,
                'TrainingTimesLastYear': training_times_last_year,
                'WorkLifeBalance': work_life_balance,
                'YearsAtCompany': years_at_company,
                'YearsInCurrentRole': years_in_current_role,
                'YearsSinceLastPromotion': years_since_last_promotion,
                'YearsWithCurrManager': years_with_curr_manager
            }
            
            # Convert to DataFrame
            features_df = pd.DataFrame([features_dict])
            
            # Preprocess features
            features_processed = preprocess_features(features_df)
            
            # Make prediction
            prediction, prediction_proba = make_prediction(model, scaler, features_processed)
            
            if prediction is not None:
                # Display results
                st.header("Prediction Results")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    if prediction[0] == 1:
                        st.error("🚨 **HIGH RISK**: Employee likely to leave")
                    else:
                        st.success("✅ **LOW RISK**: Employee likely to stay")
                
                with col2:
                    attrition_prob = prediction_proba[0][1] * 100
                    st.metric("Attrition Probability", f"{attrition_prob:.1f}%")
                
                # Probability breakdown
                st.subheader("Probability Breakdown")
                prob_df = pd.DataFrame({
                    'Outcome': ['Stay', 'Leave'],
                    'Probability': [prediction_proba[0][0], prediction_proba[0][1]]
                })
                st.bar_chart(prob_df.set_index('Outcome'))

def batch_prediction(model, scaler):
    """Handle batch prediction from CSV upload"""
    st.header("Batch Prediction (CSV Upload)")
    
    st.markdown("""
    Upload a CSV file with employee data to get predictions for multiple employees.
    The CSV should contain the same columns as the training data (excluding 'Attrition').
    """)
    
    # File uploader
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    
    if uploaded_file is not None:
        try:
            # Read the uploaded file
            df = pd.read_csv(uploaded_file)
            
            st.subheader("Uploaded Data Preview")
            st.dataframe(df.head())
            
            # Check if required columns are present
            required_columns = [
                'Age', 'BusinessTravel', 'DailyRate', 'Department', 'DistanceFromHome',
                'Education', 'EducationField', 'EnvironmentSatisfaction', 'Gender',
                'HourlyRate', 'JobInvolvement', 'JobLevel', 'JobRole', 'JobSatisfaction',
                'MaritalStatus', 'MonthlyIncome', 'MonthlyRate', 'NumCompaniesWorked',
                'OverTime', 'PercentSalaryHike', 'PerformanceRating', 'RelationshipSatisfaction',
                'StockOptionLevel', 'TotalWorkingYears', 'TrainingTimesLastYear',
                'WorkLifeBalance', 'YearsAtCompany', 'YearsInCurrentRole',
                'YearsSinceLastPromotion', 'YearsWithCurrManager'
            ]
            
            # Add constant columns if missing
            if 'EmployeeCount' not in df.columns:
                df['EmployeeCount'] = 1
            if 'EmployeeNumber' not in df.columns:
                df['EmployeeNumber'] = range(1, len(df) + 1)
            if 'Over18' not in df.columns:
                df['Over18'] = 'Y'
            if 'StandardHours' not in df.columns:
                df['StandardHours'] = 80
            
            # Remove Attrition column if present
            if 'Attrition' in df.columns:
                df = df.drop('Attrition', axis=1)
            
            # Preprocess features
            df_processed = preprocess_features(df)
            
            # Make predictions
            predictions, prediction_probas = make_prediction(model, scaler, df_processed)
            
            if predictions is not None:
                # Add predictions to original dataframe
                results_df = df.copy()
                results_df['Predicted_Attrition'] = ['Yes' if p == 1 else 'No' for p in predictions]
                results_df['Attrition_Probability'] = [f"{prob[1]*100:.1f}%" for prob in prediction_probas]
                results_df['Risk_Level'] = ['High' if p == 1 else 'Low' for p in predictions]
                
                st.subheader("Prediction Results")
                st.dataframe(results_df)
                
                # Summary statistics
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    total_employees = len(results_df)
                    st.metric("Total Employees", total_employees)
                
                with col2:
                    high_risk = sum(predictions)
                    st.metric("High Risk Employees", high_risk)
                
                with col3:
                    risk_percentage = (high_risk / total_employees) * 100
                    st.metric("Risk Percentage", f"{risk_percentage:.1f}%")
                
                # Download results
                csv_buffer = io.StringIO()
                results_df.to_csv(csv_buffer, index=False)
                csv_data = csv_buffer.getvalue()
                
                st.download_button(
                    label="📥 Download Results as CSV",
                    data=csv_data,
                    file_name="attrition_predictions.csv",
                    mime="text/csv"
                )
                
        except Exception as e:
            st.error(f"Error processing file: {str(e)}")

if __name__ == "__main__":
    main()