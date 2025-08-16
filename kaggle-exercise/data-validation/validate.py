import pandas as pd
from sklearn.Tree import DecisionTreeRegressor


# get the file path
iowa_file_path = "../train.csv"

# read the training data
# using pandas
home_data = pd.read_csv(iowa_file_path )


# remove the missing values from the training dataset
home_data = home_data.dropna(axis=0)

# prediction target
y = home_data.SalePrice

# chossing features 
feature_names = ["LotArea", "YearBuilt", "1stFlrSF", "2ndFlrSF", "FullBath", "BedroomAbvGr"]
X = home_data[feature_names]

# random state for same result on each run
iowa_model = DecisionTreeRegressor(random_state=1)

# fit the model
iowa_model.fit(X, y)

# make predictions
predictions = iowa_model.predict(X)

print("Predictions for the first five houses:")
print(predictions[:5])
