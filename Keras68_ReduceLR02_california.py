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
from sklearn.datasets import fetch_california_housing
import ssl
ssl._create_default_https_context = ssl._create_unverified_context
from sklearn.metrics import r2_score
import time
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.callbacks import ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

#1. 데이터
dataset  = fetch_california_housing()
#dataset = pd.DataFrame(data=housing.data, columns=housing.feature_names)
#print(dataset.info())
#exit()
x = dataset.data
y = dataset.target

x_train, x_test, y_train, y_test = train_test_split(x,y,
                                                    test_size= 0.2,random_state= 36) #6, 21, 36
      
#2. 모델 구성
model = Sequential()
model.add(Dense(400, input_dim = 8, activation='relu'))
model.add(Dense(400, activation='relu'))
model.add(Dense(300, activation='relu'))
model.add(Dense(300, activation='relu'))
model.add(Dense(300, activation='relu'))
model.add(Dense(50, activation='relu'))
model.add(Dense(20, activation='relu'))
model.add(Dense(1))


#3. 컴파일, 훈련
model.compile(loss='mse', optimizer=Adam(learning_rate=0.01))

es = EarlyStopping(monitor='val_loss', mode='min',
                   patience=20, verbose=1,
                   restore_best_weights=True)

rlr = ReduceLROnPlateau(monitor='val_loss', mode='auto',
                        patience=10, verbose=1,
                        factor=0.5,
                        )
              
# factor가 0.5일 때 lr은 0.1 / 0.05 / 0.025 / 0.0125
# factor가 0.1일 때 lr은 0.1 / 0.01 / 0.001 / 0.0001

start = time.time()
hist = model.fit(x_train, y_train,epochs= 100, batch_size= 32,
                 verbose=1,
                 validation_split=0.1,
                 callbacks= [es, rlr])#,class_weight=class_weights,)
end = time.time()

x_pred = model.predict(x_test)
r2 = r2_score(y_test, x_pred)
print(r2)
print("걸린시간 :",end-start)
# GPU 있다
# 걸린시간 : 138.6830358505249
# GPU 없다
# 걸린시간 : 70.0864520072937