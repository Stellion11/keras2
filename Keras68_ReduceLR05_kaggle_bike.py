# 67-2 카피

# Keras31_gpu_test02_california 복붙
import sklearn as sk
#print(sk.__version__) #1.1.3
import tensorflow as tf
#print(tf.__version__) #2.9.3

from keras.models import Sequential
import numpy as np
import pandas as pd # 전처리 
from tensorflow.python.keras.layers import Dense
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
import time
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.callbacks import ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

path = './_data/kaggle/bike/'           # 상대경로 : 대소문자 구분X

train_csv = pd.read_csv(path + 'train.csv', index_col=0)
test_csv = pd.read_csv(path + 'test.csv', index_col=0)
submission_csv = pd.read_csv(path + 'sampleSubmission.csv')

print(train_csv)
print(train_csv.shape)          # (10886, 11)
print(test_csv.shape)           # (6493, 8)
print(submission_csv.shape)     # (6493, 2)

# 결측치 확인
print(train_csv.info())
print(train_csv.isna().sum())       # 결측치 없음
print(train_csv.isnull().sum())     # 결측치 없음


####### x와 y 분리 ######
x = train_csv.drop(['casual', 'registered', 'count'], axis=1)    # test셋에는 없는 casual, registered, y가 될 count는 x에서 제거
print(x)        # [10886 rows x 8 columns] : 데이터프레임(판다스에서의 행렬)
y = train_csv['count']
print(y)
print(y.shape)  # (10886,) : 시리즈(판다스에서의 벡터)

# 1. 데이터
x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.2,
    random_state=52,
)

from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, MaxAbsScaler
scaler_minmax = MinMaxScaler()
scaler_std = StandardScaler()
scaler_rob = RobustScaler()
scaler_maxabs = MaxAbsScaler()

x_train = scaler_std.fit_transform(x_train)
x_test = scaler_std.transform(x_test)

input_dim = x.shape[1]

#2. 모델 구성
model = Sequential()
model.add(Dense(128, input_dim = input_dim, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(16, activation='relu'))
model.add(Dense(8, activation='relu'))
model.add(Dense(1, activation='linear'))


#3. 컴파일, 훈련
model.compile(loss='mse', optimizer=Adam(learning_rate=0.01))

es = EarlyStopping(monitor='val_loss', mode='min',
                   patience=30, verbose=1,
                   restore_best_weights=True)

rlr = ReduceLROnPlateau(monitor='val_loss', mode='auto',
                        patience=20, verbose=1,
                        factor=0.1,
                        )
              
# factor가 0.5일 때 lr은 0.1 / 0.05 / 0.025 / 0.0125
# factor가 0.1일 때 lr은 0.1 / 0.01 / 0.001 / 0.0001

start = time.time()
hist = model.fit(x_train, y_train,epochs= 500, batch_size= 32,
                 verbose=1,
                 validation_split=0.15,
                 callbacks= [es, rlr])#,class_weight=class_weights,)
end = time.time()

x_pred = model.predict(x_test)
mse = mean_squared_error(y_test, x_pred)
r2 = r2_score(y_test, x_pred)

print(f"🔍 MSE : {mse:.4f}")
print(f"✅ R²  : {r2:.4f}")
print(f"⏱️ 걸린시간 : {end-start:.2f}초")


# 🔍 MSE : 23445.3116
# ✅ R²  : 0.3279
# ⏱️ 걸린시간 : 18.71초