import numpy as np
from sklearn.linear_model import LinearRegression

# Data
hours = np.array([1,2,3,4,5]).reshape(-1,1)
marks = np.array([20,40,50,60,80])

# Model
model = LinearRegression()
model.fit(hours, marks)

# Prediction
print("Prediction for 6 hours:", model.predict([[6]]))
