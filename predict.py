import joblib
import pandas as pd
from dotenv import load_dotenv
import os
from supabase import create_client, Client


# Load model
model = joblib.load('rf_model.pkl')


#connect with supabase
load_dotenv()
url = os.getenv("SUPABASE_URL") 
key = os.getenv("SUPABASE_KEY")
supabase: Client = create_client(url, key)


#read data from table.
resp = supabase.table('profiles').select('id,questionnaire_answers').execute()
rows = resp.data  # a list of dicts
print(rows)

#converting rows to model input
question_map = {
    "1": "Body Size",
    "2": "Body Weight",
    "3": "Height",
    "4": "Bone Structure",
    "5": "Complexion",
    "6": "General feel of skin",
    "7": "Texture of Skin",
    "8": "Hair Color",
    "9": "Appearance of Hair",
    "10": "Shape of face",
    "11": "Eyes",
    "12": "Eyelashes",
    "13": "Blinking of Eyes",
    "14": "Cheeks",
    "15": "Nose",
    "16": "Teeth and gums",
    "17": "Lips",
    "18": "Nails",
    "19": "Appetite",
    "20": "Liking tastes",
    "21": "Metabolism Type",
    "22": "Climate Preference",
    "23": "Stress Levels",
    "24": "Sleep Patterns",
    "25": "Dietary Habits",
    "26": "Physical Activity Level",
    "27": "Water Intake",
    "28": "Digestion Quality",
    "29": "Skin Sensitivity"
}
for row in rows:
    answers_num_keys = row['questionnaire_answers']

    # map "1","2",... to real column names
    answers_named = {
        question_map[k]: v for k, v in answers_num_keys.items() if k in question_map
    }

    # create DataFrame for one person
    df = pd.DataFrame([answers_named])
    # ensure all expected columns present
    for col in model.feature_names_in_:
        if col not in df.columns:
            df[col] = None  # imputer will handle missing

    df = df[model.feature_names_in_]  # keep column order

    prediction = model.predict(df)[0]
    probabilities = dict(zip(model.classes_, model.predict_proba(df)[0]))

    print(f"Profile {row['id']}")
    print("Predicted Dosha:", prediction)
    print("Probabilities:", probabilities)
    print("-----")
