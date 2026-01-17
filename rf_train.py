import pandas as pd
import numpy as np
import pickle



from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer


from sklearn.pipeline import Pipeline

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

from sklearn.model_selection import cross_val_score

from sklearn.model_selection import GridSearchCV




df = pd.read_csv("EW-MAX.csv")
df.head()


# Step 1: Missing value Check
df.isna().sum()



X = df.drop(columns=['Adj_Close', 'Date'])
y = df['Adj_Close']

num_features  = X.columns

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_features)
    ]
)


#Step 2: Outliers Check

Q1 = df['Adj_Close'].quantile(0.25)
Q3 = df['Adj_Close'].quantile(0.75)
IQR = Q3-Q1


outliers = df[
    (df['Adj_Close'] < Q1 - 1.5*IQR )| (df['Adj_Close'] > Q3 + 1.5*IQR)
]

outliers.shape


#Step 3: Outliers Remove
df = df[
    (df['Adj_Close'] >= Q1 - 1.5*IQR) &
    (df['Adj_Close'] <= Q3 + 1.5*IQR)
]

after_shape = df.shape
print("after outlier removal:", after_shape)


#Step 4: Feature Eng
df['Close_data'] = df['Close'].shift(1)
df['Vol_data'] = df['Volume'].shift(1)
df.dropna(inplace=True)

X = df.drop(columns=['Adj_Close', 'Date'])
y = df['Adj_Close']


num_features = X.columns

preprocessor = ColumnTransformer(
    [('num', StandardScaler(), num_features)]
)






# Model Training
X_train, X_test, y_train, y_test  = train_test_split(
    X, y, test_size = 0.2, shuffle=False
)

pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('model', RandomForestRegressor(n_estimators=200, random_state=42))
])

pipeline.fit(X_train, y_train)



# Cross Validation
cv_scores = cross_val_score( pipeline, X_train, y_train, cv=5, scoring='neg_root_mean_squared_error')

rmse = np.sqrt(-cv_scores)
rmse.mean(), rmse.std()




# Hyperparameter Tuning

param_grid ={
    'model__n_estimators':[100, 200],
    'model__max_depth':[None, 10, 20]
}


grid = GridSearchCV(pipeline,param_grid, cv=5, scoring='neg_root_mean_squared_error', n_jobs=-1 )

grid.fit(X_train,y_train)
grid.best_params_



# Best Model Selection
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


best_model = grid.best_estimator_

y_pred = best_model.predict(X_test)

print("r2: ", r2_score(y_test, y_pred))
print("RMSE" , np.sqrt(mean_squared_error(y_test, y_pred)))
print("MAE" , mean_absolute_error(y_test, y_pred))

with open("stock_price_pipeline.pkl", "wb") as f:
    pickle.dump(best_model, f)

print("pipeline saved as stock_price_pipeline.pkl")