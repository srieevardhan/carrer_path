import numpy as np
import joblib
from flask import Flask, request, render_template

# Create a Flask app instance
app = Flask(__name__)

# Define the paths to your saved files
MODEL_PATH = 'models/career_predictor_model.pkl'
LE_FIELD_PATH = 'models/le_field.pkl'
LE_LEADERSHIP_PATH = 'models/le_leadership.pkl'
LE_RESEARCH_PATH = 'models/le_research.pkl'

# Load the trained model and label encoders
try:
    model = joblib.load(MODEL_PATH)
    le_field = joblib.load(LE_FIELD_PATH)
    le_leadership = joblib.load(LE_LEADERSHIP_PATH)
    le_research = joblib.load(LE_RESEARCH_PATH)
except FileNotFoundError:
    print("Error: Model or encoder files not found. Please ensure they are in the 'models' folder.")
    model = None # Set to None to prevent errors
    le_field = None
    le_leadership = None
    le_research = None

@app.route('/')
def home():
    """Renders the main input form page."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handles the form submission and returns a prediction."""
    if not model or not le_field or not le_leadership or not le_research:
        return "Error: Machine learning models could not be loaded. Check your 'models' folder.", 500

    try:
        # Get raw data from the form. The order matches the HTML form.
        form_values = [x for x in request.form.values()]
        
        # Preprocess categorical features using the loaded encoders
        field = form_values[0]
        field_encoded = le_field.transform([field])[0]
        
        leadership_positions = form_values[5]
        leadership_encoded = le_leadership.transform([leadership_positions])[0]
        
        research_experience = form_values[7]
        research_encoded = le_research.transform([research_experience])[0]
        
        # Convert numerical features to float
        gpa = float(form_values[1])
        extracurricular_activities = float(form_values[2])
        internships = float(form_values[3])
        projects = float(form_values[4])
        field_specific_courses = float(form_values[6])
        industry_certifications = float(form_values[8])
        coding_skills = float(form_values[9])
        communication_skills = float(form_values[10])
        problem_solving_skills = float(form_values[11])
        teamwork_skills = float(form_values[12])
        analytical_skills = float(form_values[13])
        presentation_skills = float(form_values[14])
        networking_skills = float(form_values[15])
        
        # Calculate Total_Skills as in the original notebook
        total_skills = (
            coding_skills + communication_skills + problem_solving_skills +
            teamwork_skills + analytical_skills + presentation_skills +
            networking_skills
        )

        # Create the feature array in the correct order for the model
        # Features: 'GPA', 'Extracurricular_Activities', 'Internships', 'Projects', 
        # 'Field_Specific_Courses', 'Industry_Certifications', 'Field_encoded', 
        # 'Leadership_encoded', 'Research_encoded', 'Total_Skills'
        final_features = np.array([[
            gpa,
            extracurricular_activities,
            internships,
            projects,
            field_specific_courses,
            industry_certifications,
            field_encoded,
            leadership_encoded,
            research_encoded,
            total_skills
        ]])
        
        # Make the prediction
        prediction = model.predict(final_features)
        output = prediction[0]
        
        # Render the result on a new page
        return render_template('result.html', prediction_text=f'The predicted career path is: {output}')
    
    except (ValueError, IndexError) as e:
        return render_template('index.html', error_message=f'Invalid input. Please check your data. Error: {e}')
    except Exception as e:
        return render_template('index.html', error_message=f'An unexpected error occurred: {e}')


if __name__ == "__main__":
    app.run(debug=True,port=5001)