"""Train model secara lokal dan simpan .pkl yang kompatibel."""
import os, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

BASE = os.path.dirname(os.path.abspath(__file__))
RANDOM_STATE = 42

print("Loading data...")
data = pd.read_excel(os.path.join(BASE, 'DatasetPenjualanToko.xlsx'))
data.columns = data.columns.str.strip().str.replace(' ', '_', regex=False)
data['Date'] = pd.to_datetime(data['Date'], errors='coerce')
for c in data.select_dtypes('object').columns:
    data[c] = data[c].astype(str).str.strip()

# Holiday
hdf = pd.read_excel(os.path.join(BASE, 'Hari_Libur_Nasional_Indonesia_2023_2024.xlsx'))
hs = hdf.iloc[:, 0].str.split(',', expand=True)
hs.columns = ['Tanggal','Tahun','Nama','Jenis']
hs['Tanggal'] = pd.to_datetime(hs['Tanggal'])
hs['Jenis'] = hs['Jenis'].str.strip()
hall = set(hs['Tanggal'])
hnat = set(hs[hs['Jenis']=='Libur Nasional']['Tanggal'])
hcuti = set(hs[hs['Jenis']=='Cuti Bersama']['Tanggal'])
hsorted = sorted(hall)

print("Feature engineering...")
data['Year'] = data['Date'].dt.year
data['Month'] = data['Date'].dt.month
data['Day'] = data['Date'].dt.day
data['DayOfWeek'] = data['Date'].dt.dayofweek
data['IsWeekend'] = data['DayOfWeek'].isin([5,6]).astype(int)
data['Month_Sin'] = np.sin(2*np.pi*data['Month']/12)
data['Month_Cos'] = np.cos(2*np.pi*data['Month']/12)
data['Quarter'] = data['Date'].dt.quarter
data['Margin_Per_Unit'] = data['Unit_Price'] - data['Unit_Cost']
data['Margin_Ratio'] = np.where(data['Unit_Price']!=0, data['Margin_Per_Unit']/data['Unit_Price'], 0)
data['Price_Category'] = pd.cut(data['Unit_Price'], bins=[0,5000,15000,35000,float('inf')], labels=[0,1,2,3]).astype(int)
data['Is_Holiday'] = data['Date'].isin(hall).astype(int)
data['Is_National_Holiday'] = data['Date'].isin(hnat).astype(int)
data['Is_Cuti_Bersama'] = data['Date'].isin(hcuti).astype(int)
data['Days_To_Nearest_Holiday'] = data['Date'].apply(lambda d: min([abs((d-h).days) for h in hsorted]) if hsorted else 999)
data['Near_Holiday_3days'] = (data['Days_To_Nearest_Holiday']<=3).astype(int)
data['Near_Holiday_7days'] = (data['Days_To_Nearest_Holiday']<=7).astype(int)
data['Profit'] = data['Margin_Per_Unit'] * data['Units_Sold']

print("Aggregating data...")
group_cols = ['Product_Name','Category','Year','Month']
data_agg = data.groupby(group_cols).agg(
    Avg_Units_Sold=('Units_Sold','mean'), Std_Units_Sold=('Units_Sold','std'),
    Total_Units_Sold=('Units_Sold','sum'), Transaction_Count=('Units_Sold','count'),
    Avg_Unit_Price=('Unit_Price','mean'), Avg_Unit_Cost=('Unit_Cost','mean'),
    Avg_Revenue=('Revenue','mean'), Total_Revenue=('Revenue','sum'),
    Avg_Margin=('Margin_Per_Unit','mean'), Avg_Margin_Ratio=('Margin_Ratio','mean'),
    Holiday_Ratio=('Is_Holiday','mean'), Avg_Near_Holiday=('Near_Holiday_7days','mean'),
    Avg_Price_Category=('Price_Category','mean'),
).reset_index()
data_agg['Month_Sin'] = np.sin(2*np.pi*data_agg['Month']/12)
data_agg['Month_Cos'] = np.cos(2*np.pi*data_agg['Month']/12)
data_agg['Quarter'] = ((data_agg['Month']-1)//3)+1
data_agg['Std_Units_Sold'] = data_agg['Std_Units_Sold'].fillna(0)

categorical_features = ['Product_Name','Category']
numeric_features = ['Year','Month','Quarter','Month_Sin','Month_Cos','Avg_Unit_Price','Avg_Unit_Cost',
                    'Avg_Margin','Avg_Margin_Ratio','Avg_Price_Category','Holiday_Ratio','Avg_Near_Holiday','Transaction_Count']
feature_cols = categorical_features + numeric_features

X = data_agg[feature_cols]; y = data_agg['Avg_Units_Sold']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=data_agg['Month'])

try:
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
except TypeError:
    ohe = OneHotEncoder(handle_unknown="ignore", sparse=True)

preprocessor = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),("scaler", StandardScaler())]), numeric_features),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),("onehot", ohe)]), categorical_features)
], remainder="drop")

print("Training Gradient Boosting...")
model = Pipeline([('preprocessor', preprocessor),
    ('model', GradientBoostingRegressor(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, min_samples_leaf=5, random_state=RANDOM_STATE))])
model.fit(X_train, y_train)
yp = np.maximum(model.predict(X_test), 0)

mae = mean_absolute_error(y_test, yp)
rmse = np.sqrt(mean_squared_error(y_test, yp))
r2 = r2_score(y_test, yp)
print(f"MAE: {mae:.4f} | RMSE: {rmse:.4f} | R2: {r2:.4f}")

out = os.path.join(BASE, 'best_sales_demand_model.pkl')
joblib.dump({'model': model, 'model_name': 'Gradient Boosting',
    'feature_cols': feature_cols, 'categorical_features': categorical_features,
    'numeric_features': numeric_features, 'data_agg': data_agg}, out)
print(f"Model saved: {out}")
