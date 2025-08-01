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
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.callbacks import ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

# 1.데이터
path = './_data/kaggle/bank/'

train_csv = pd.read_csv(path + 'train.csv', index_col=0)
test_csv = pd.read_csv(path + 'test.csv', index_col=0)
submission_csv = pd.read_csv(path + 'sample_submission.csv')

#  shape 확인
print(train_csv.shape)          # (165034, 13)
print(test_csv.shape)           # (110023, 12)
print(submission_csv.shape)     # (110023, 2)

# 문자 데이터 수치화(인코딩)
from sklearn.preprocessing import LabelEncoder
le_geo = LabelEncoder() # 인스턴스화
le_gen = LabelEncoder()
train_csv['Geography'] = le_geo.fit_transform(train_csv['Geography'])   # fit 함수 + transform 함친 합친 함수 : 변환해서 적용
# # 아래 2줄이랑 같다.
# le_geo.fit(train_csv['Geography'])                                    # 'Geography' 컬럼을 기준으로 인코딩한다.
# train_csv['Geography'] = le_geo.transform(train_csv['Geography'])     # 적용하고 train_csv['컬럼']에 입력함.
train_csv['Gender'] = le_gen.fit_transform(train_csv['Gender'])

# 테스트 데이터도 수치화해야한다. 위에서 인스턴스가 이미 fit해놨기때문에 transform만 적용한다.
test_csv['Geography'] = le_geo.transform(test_csv['Geography'])
test_csv['Gender'] = le_gen.transform(test_csv['Gender'])


train_csv = train_csv.drop(["CustomerId", "Surname"], axis=1)
test_csv = test_csv.drop(["CustomerId", "Surname"], axis=1)
print(test_csv.shape)   # (110023, 10)

x = train_csv.drop(['Exited'], axis=1)  
print(x.shape)  # (165034, 10)
y = train_csv['Exited']
print(y.shape)  # (165034,)

x_train, x_test, y_train, y_test = train_test_split(
    x,y,
    train_size=0.7,
    random_state=8282,
    shuffle=True,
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


# ✅ accuracy : 0.8606774252186383
# ✅ F1 Score : 0.637023784466428
# ⏱️ 걸린시간 : 144.16초