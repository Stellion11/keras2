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
from sklearn.metrics import accuracy_score, f1_score
import time
import tensorflow as tf
from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.callbacks import ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam


# 1. Fashion MNIST 데이터 로드 및 전처리
(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()

print(x_train.shape, y_train.shape)  # (60000, 28, 28) (60000,)
print(x_test.shape, y_test.shape)    # (10000, 28, 28) (10000,)

# 이미지 스케일링: 0-255 -> 0-1
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0 
print(np.max(x_train), np.min(x_train)) # 1.0 0.0
print(np.max(x_test), np.min(x_test))   # 1.0 0.0

x_train=x_train.reshape(x_train.shape[0],x_train.shape[1]*x_train.shape[2])
x_test=x_test.reshape(x_test.shape[0],x_test.shape[1]*x_test.shape[2])

from sklearn.preprocessing import OneHotEncoder
ohe =OneHotEncoder(sparse=False) # False : numpy array / True : spase matrix
y_train=y_train.reshape(60000,1)
y_test=y_test.reshape(-1,1)  # -1 : 데이터의 끝을 뜻함 (이 데이터에서는 10000을 뜻함)
print(y_train.shape, y_test.shape) #(60000, 1) (10000, 1)
y_train=ohe.fit_transform(y_train)
y_test=ohe.fit_transform(y_test)
print(y_train.shape, y_test.shape) # (60000, 10) (10000, 10)

from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, MaxAbsScaler
scaler_minmax = MinMaxScaler()
scaler_std = StandardScaler()
scaler_rob = RobustScaler()
scaler_maxabs = MaxAbsScaler()

x_train = scaler_std.fit_transform(x_train)
x_test = scaler_std.transform(x_test)

input_dim = x_train.shape[1]
print(x_train.shape, y_train.shape)

exit()
#2. 모델 구성
model = Sequential()
model.add(Dense(128, input_dim = input_dim, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(16, activation='relu'))
model.add(Dense(8, activation='relu'))
model.add(Dense(1, activation='sigmoid'))


#3. 컴파일, 훈련
model.compile(loss='binary_crossentropy', optimizer=Adam(learning_rate=0.01),
              metrics=['accuracy'])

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

#4. 평가, 예측
results = model.evaluate(x_test, y_test)
print("loss : ", results[0]) 
print("acc  : ", results[1]) 

y_pred = model.predict(x_test)
y_pred = (y_pred > 0.5).astype(int)  

# 분류 지표
accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

# 출력
print("✅ accuracy :", accuracy)
print("✅ F1 Score :", f1)
print(f"⏱️ 걸린시간 : {end-start:.2f}초")


