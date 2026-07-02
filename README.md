California Housing Price Prediction 🏠

A professional Machine Learning project that predicts California housing prices using various housing and geographical features such as income, location, population, rooms, and ocean proximity.

The project uses Gradient Boosting Regressor with a complete ML pipeline including:

Data preprocessing
Feature engineering
Hyperparameter tuning
Model evaluation
Joblib model saving
Professional Streamlit deployment
📌 Features
California house price prediction
Real-time prediction system
Professional Streamlit UI
Feature engineering pipeline
Hyperparameter tuning using RandomizedSearchCV
Deployment-ready architecture
Saved trained model using Joblib
🧠 Machine Learning Workflow
Load dataset
Handle missing values
Encode categorical features
Scale numerical features
Perform feature engineering
Build ML pipeline
Train Gradient Boosting model
Tune hyperparameters
Evaluate model performance
Save model using Joblib
Deploy with Streamlit
📂 Project Structure
housing-project/
│
├── housing.csv
├── train_model.py
├── app.py
├── model.pkl
└── README.md
📊 Dataset Features
Feature	Description
longitude	Longitude coordinate
latitude	Latitude coordinate
housing_median_age	Median house age
total_rooms	Total rooms
total_bedrooms	Total bedrooms
population	Population in district
households	Number of households
median_income	Median income
ocean_proximity	Distance from ocean
median_house_value	Target variable
🏗️ Feature Engineering

Additional features were created to improve model performance:

Engineered Feature	Formula
rooms_per_household	total_rooms / households
bedrooms_per_room	total_bedrooms / total_rooms
population_per_household	population / households
🤖 Model Used
Gradient Boosting Regressor

Gradient Boosting was selected because:

Excellent performance on tabular data
Captures non-linear relationships
Strong prediction accuracy
Handles complex feature interactions
⚙️ Technologies Used
Python
Pandas
NumPy
Scikit-learn
SciPy
Joblib
Streamlit
🚀 Installation
Clone Repository
git clone https://github.com/Abdul-Rehman-5/california-housing-prediction.git
cd california-housing-prediction
📦 Install Dependencies
pip install -r requirements.txt

Or manually:

pip install pandas numpy scikit-learn scipy streamlit joblib
🧪 Train Model
python train_model.py

This will:

preprocess data
tune hyperparameters
train the model
generate model.pkl
🌐 Run Streamlit App
python -m streamlit run app.py
📈 Model Evaluation Metrics

The model is evaluated using:

RMSE (Root Mean Squared Error)
MAE (Mean Absolute Error)
R² Score

These metrics help measure prediction accuracy and model performance.

🔧 Hyperparameter Tuning

The project uses:

RandomizedSearchCV

Tuned parameters include:

n_estimators
learning_rate
max_depth
min_samples_split
min_samples_leaf

RandomizedSearchCV was used for:

Faster optimization
Efficient parameter search
Better model performance
💾 Model Saving

The final trained model is saved using:

joblib.dump(best_model, "model.pkl")

Advantages:

Faster loading
No retraining needed
Easy deployment
🖥️ Streamlit Application

The professional Streamlit app includes:

Sidebar input controls
Real-time house price prediction
Dataset insights
Input summary
Clean modern UI
🔮 Future Improvements
Add XGBoost or LightGBM
Add feature importance visualization
Deploy on cloud platforms
Add interactive charts
Implement map-based prediction
Add SHAP explainability
📚 References
Scikit-learn Documentation
Streamlit Documentation
California Housing Dataset
Python Official Documentation
Hands-On Machine Learning with Scikit-Learn
👨‍💻 Author

Abdul REhman
