print("Hello, welcome to StockAI world!!")

#Step 1: Fetch historical stock data based on user input of ticker symbol
import yfinance as yf

ticker = input("Enter Stock Ticker: ").upper() #convert to uppercase
data = yf.download(ticker, period='20y') # 20 years of Daily data ["data" is a Panda DataFrame cos the yfinance library works with Panda DataFrames automatically]
print(data.head)


#Step 2: Prepare the dataset
import pandas as pd

data['MA10'] = data['Close'].rolling(10).mean() #create new column in DataFrame for 10-day moving average because yfinance's data does not contain the 10MA indicator by default
data['MA50'] = data['Close'].rolling(50).mean() #create new column in DataFrame for 50-day moving average because yfinance's data does not contain the 50MA indicator by default

data = data.dropna() #removes rows with missing values (NaN) which can occur due to the rolling mean calculations at the beginning of the dataset (e.g. calculating 10-day moving average for Day 7 will return NaN row)

#X is input variables, Y is output
X = data[['Open', 'High', 'Low', 'Close', 'Volume', 'MA10', 'MA50']] #features for the model (input variables)
shift_days = 5 
Y = data['Close'].shift(-shift_days) #"-shift_days" means that data is shifted up by 5 (a side effect is that the last 5 rows will be NaN), target variable (output variable) which is the closing price shifted 63 days into the future (i.e. the closing price 1 week from now) [Btw, there are approximately 5 trading days a week]

X = X.iloc[:-shift_days] #delete last 5 rows (Alternative: X = X[:-shift_days] works exactly the same too in this case)
Y = Y.iloc[:-shift_days] #delete last 5 rows (Alternative: Y = Y[:-shift_days] works exactly the same too in this case)


#Step 3: Split data

from sklearn.model_selection import train_test_split #Memory/Time saving: We do not import the whole sklearn module, we simply import the "train_test_split" subset of sklearn module

# X_train, X_test, Y_train, Y_test are 4 objects returned from train_test_split()
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, shuffle=False) # 20% test, 80% train, shuffle=False means we do NOT random shuffle data cos we need the time-element so if u shuffle u mess up the order


#Step 4: Create and Train the model
from sklearn.linear_model import LinearRegression

model = LinearRegression() #create the model

model.fit(X_train, Y_train) #train the model


#Step 5: Make predictions
Y_pred = model.predict(X_test)
#model.predict(X_test) uses the coefficients the model learnt from training in Step 4 to predict the output (Y_pred) based on features of X_test dataset
#Y_pred is a NumPy Array containing predictions, same length as X_test


#Step 6: Evaluate Model Performance
#we will use 2 diff indicators: MAE (Mean Absolute Error) and R² Score
from sklearn.metrics import mean_absolute_error, r2_score

mae = mean_absolute_error(Y_test, Y_pred) #calc MAE

r2 = r2_score(Y_test, Y_pred) #calc R² Score

print("Mean Absolute Error:", mae)
print("R² Score:", r2)

'''
My Current Accuracy:

For S&P500 SPY ticker:
Mean Absolute Error: 8.09247881250013
R² Score: 0.9897888796589889

For Nasdaq QQQ ticker:
Mean Absolute Error: 9.288033501336555
R² Score: 0.9888339124481522

For META ticker:
Mean Absolute Error: 20.295699071777833
R² Score: 0.963674615616803

For MSFT ticker:
Mean Absolute Error: 9.906849528788497
R² Score: 0.9784812615728068

For AMZN Ticker:
Mean Absolute Error: 5.93257811268558
R² Score: 0.9711263543127868
'''
