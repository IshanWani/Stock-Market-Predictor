import requests,time,re,os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from datetime import datetime,timezone,timedelta
from scipy.signal import argrelextrema
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler
import yfinance as yf



def timestamp(dt):
    # 0.459 days after Unix epoch (Jan 1, 1970)
    epoch = datetime.fromtimestamp(0.459 * 86400, timezone.utc)
    delta = dt - epoch
    return int(delta.total_seconds() * 100)  # e.g., timestamp in centiseconds

def linear_regression(x,y):
    lr = LinearRegression()
    lr.fit(x,y)

    return lr.coef_[0][0]

def n_day_regression(n,df,idxs):
    #variable 
    _varname_ = f'{n}_reg'
    df[_varname_]= np.nan

    for idx in idxs:
        if idx > n:
            y = df['close'][idx-n:idx].to_numpy()
            x = np.arange(0,n)

            #reshape
            y = y.reshape(y.shape[0],1)
            x = x.reshape(x.shape[0],1)

            #calculate regression coefficient
            coef = linear_regression(x,y)
            df.loc[idx,_varname_] = coef

    
    return df

def normalized_values(high,low,close):

    #epsilon to avoid deletion by 0
    epsilon = 10e-10

    normalized_value = (close - low)/(high - low + epsilon)

    return normalized_value


def get_stock_price(stock,date):
    
    start_date = date - timedelta(days = 10)
    end_date = date + timedelta(days = 1)


    data = yf.download(stock,start=start_date.strftime('%Y-%m-%d'),end=end_date.strftime('%Y-%m-%d'),progress= False,auto_adjust= True)


    # Normalize index to remove time component
    data.index = data.index.normalize()

    try:
        # Try to get the closing price for the exact date
        return float(data.loc[date]['Close'])
    except KeyError:
        # If date is missing (market closed), return None
        return None

# stock_symbol = "AAPL"
# query_date = datetime(2024, 4, 25)

# price = get_stock_price(stock_symbol, query_date)

# print(price)

# if price:
#     print(f"Closing price of {stock_symbol} on {query_date.date()}: ${price:.2f}")
# else:
#     print(f"No trading data available for {stock_symbol} on {query_date.date()}.")

def get_data(stock,start_date = None,end_date = None , n=10):

    # Default date range if not provided
    if not start_date:
        start_date = datetime(2007, 1, 1)
    if not end_date:
        end_date = datetime(2020, 12, 31)

    # Download data from yfinance
    data = yf.download(
        stock,
        start=start_date.strftime('%Y-%m-%d'),
        end=(end_date + pd.Timedelta(days=1)).strftime('%Y-%m-%d'),  # end is exclusive
        progress=False,
        auto_adjust=True
    )

    if data.empty:
        print("No data found for symbol:", stock)
        return None, None, None

    # Reset index to get 'Date' as a column
    data = data.reset_index()
    data.rename(columns={'Date': 'date', 'High': 'high', 'Low': 'low', 'Close': 'close','Volume' : 'volume'}, inplace=True)

    # Compute normalized values
    data['normalized_value'] = data.apply(lambda x: normalized_values(x.high, x.low, x.close), axis=1)

    # Local minima and maxima
    data['loc_min'] = data.iloc[argrelextrema(data['close'].values, np.less_equal, order=n)[0]]['close']
    data['loc_max'] = data.iloc[argrelextrema(data['close'].values, np.greater_equal, order=n)[0]]['close']

    # Indices where local min and max are not NaN
    idx_with_mins = np.where(~data['loc_min'].isna())[0]
    idx_with_maxs = np.where(~data['loc_max'].isna())[0]

    return data, idx_with_mins, idx_with_maxs


# data, mins, maxs = get_data('AAPL', datetime(2022, 1, 1), datetime(2022, 12, 31), n=5)

# if data is not None:
#     print("First few rows:")
#     print(data.head())
#     print("Local minima indices:", mins)
#     print("Local maxima indice

def create_train_data(stock,start_date = None,end_date = None ,n=10):

    #get data to dataframe
    data,idxs_with_mins,idxs_with_maxs = get_data(stock,start_date,end_date,n)


    #create regressions for 3, 5 and 10 days
    data = n_day_regression(3, data, list(idxs_with_mins) + list(idxs_with_maxs))
    data = n_day_regression(5, data, list(idxs_with_mins) + list(idxs_with_maxs))
    data = n_day_regression(10, data, list(idxs_with_mins) + list(idxs_with_maxs))
    data = n_day_regression(20, data, list(idxs_with_mins) + list(idxs_with_maxs))

    _data_ = data[(data['loc_min']>0)|(data['loc_max']>0)].reset_index(drop = True)


    #create a dummy variable for local_min (0) and max (1)
    _data_['target'] = [1 if x > 0 else 0 for x in _data_.loc_max]

     #columns of interest
    cols_of_interest = ['volume', 'normalized_value', '3_reg', '5_reg', '10_reg', '20_reg', 'target']
    _data_ = _data_[cols_of_interest]
    
    return _data_.dropna(axis = 0)


# train_df = create_train_data('AAPL', datetime(2022, 1, 1), datetime(2023, 1, 1), n=5)

# if train_df is not None:
#     print("Train data sample:")
#     print(train_df.head())
# else:
#     print("No data retrieved for training.")

def create_test_data_lr(stock,start_date=None,end_date=None,n=10):

    #get data to a dataframe
    data, _, _ = get_data(stock, start_date, end_date, n)
    idxs = np.arange(0, len(data))
    
    #create regressions for 3, 5 and 10 days
    data = n_day_regression(3, data, idxs)
    data = n_day_regression(5, data, idxs)
    data = n_day_regression(10, data, idxs)
    data = n_day_regression(20, data, idxs)
    
    #Columns of interest to be selected
    cols = ['close', 'volume', 'normalized_value', '3_reg', '5_reg', '10_reg', '20_reg']
    data = data[cols]

    return data.dropna(axis = 0)

# test_df = create_test_data_lr('AAPL', datetime(2023, 1, 1), datetime(2024, 1, 1), n=5)

# if test_df is not None:
#     print("Test data sample:")
#     print(test_df.head())
# else:
#     print("No data retrieved for testing.")


##--------------WE ARE LEFT TO MODIFY THIS FUNCTION MAKE SURE IT IS DONE IN THE FUTURE--------------------------------

def predict_trend(stock,_model_,start_date=None,end_date=None,n=10):

    #get data to a dataframe
    data, _, _ = get_data(stock, start_date, end_date, n)

    idxs = np.arange(0, len(data))
    #create regressions for 3, 5 and 10 days
    data = n_day_regression(3, data, idxs)
    data = n_day_regression(5, data, idxs)
    data = n_day_regression(10, data, idxs)
    data = n_day_regression(20, data, idxs)
        
    #create a column for predicted value
    data['pred'] = np.nan

    #get data
    cols = ['volume', 'normalized_value', '3_reg', '5_reg', '10_reg', '20_reg']
    x = data[cols]

    #scale the x data
    scaler = MinMaxScaler()
    x = scaler.fit_transform(x)

    for i in range(x.shape[0]):
        
        try:
            data['pred'][i] = _model_.predict(x[i, :])

        except:
            data['pred'][i] = np.nan

    return data

