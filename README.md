# Gem
A web application that predicts the price of diamonds using machine learning.
## Data
The columns of the dataset are:
1. **carat** - Weight of the diamond
2. **cut** - Quality of the cut
3. **color** - Color of the diamond
4. **clarity** - Indication of the clearness of diamond
5. **x** - Length in mm
6. **y** - Width in mm
7. **z** - Depth in mm
8. **depth** - Total depth percentage
9. **table** - Width of top of diamond relative to the widest point
10. **price** - Price of diamond in US dollars. ***Target variable***
## Preprocessing
The following preprocessing steps were performed on the dataset:
1. Checking for duplicate rows. 146 duplicate rows were identified. The duplicate rows were removed keeping only the first occurrence.
2. Checking for missing values. No missing values were identified in the dataset.
3. Outliers were identified using the IQR method and the outlier were removed.
4. Skewness of the numeric feature columns were checked. The carat column showed a slight positive skewness which was corrected using square root transformation.
5. The categorical variables were encoded using OrdinalEncoder.
6. The dataset was scaled using StandardScaler.
## Model Training
Multiple regression models were trained using the dataset of which Random Forest outperformed all the other algorithms in predicting the price of diamonds.
## Hyper Parameter Tuning
The Random Forest model was subjected to hyperparameter tuning using GridSearchCV to find the optimum parameters.
## Saving
The trained model, encoder and scaler was saved.
## User Interface
A user interface for this application was created using Streamlit.
## Docker Deployment
The project is containerized using a root Dockerfile.
### Build the image
```bash
docker build -t gem .
```
### Run the container
```bash
docker run -d --name gem -p 8501:8501 gem
```
