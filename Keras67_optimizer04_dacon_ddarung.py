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
from sklearn.metrics import r2_score
import time
import tensorflow as tf

# 1. 데이터
path = './_data/dacon/따릉이/'          # 시스템 경로에서 시작.

train_csv =  pd.read_csv(path + 'train.csv', index_col=0)     
test_csv = pd.read_csv(path + 'test.csv', index_col=0)  
submission_csv = pd.read_csv(path + 'submission.csv', index_col=0)

print(train_csv.shape)      # (1459, 10)
print(test_csv.shape)       # (715, 9)
print(submission_csv.shape) # (715, 1)

# 1. 데이터

######################################## 결측치 처리 1. 삭제 ########################################
# print(train_csv.isnull().sum())       # 컬럼별 결측치의 갯수 출력
print(train_csv.isna().sum())           # 컬럼별 결측치의 갯수 출력

# train_csv = train_csv.dropna()        # 결측치 제거
# print(train_csv.isna().sum())
# print(train_csv.info())
# print(train_csv)                      # [1328 rows x 10 columns]

######################################## 결측치 처리 2. 평균값 넣기 ########################################
train_csv = train_csv.fillna(train_csv.mean())
print(train_csv.isna().sum())
print(train_csv.info())

########################################  test_csv 결측치 확인 및 처리 ########################################
# test_csv는 결측치 있을 경우 절대 삭제하면 안된다. 답안지에 해당하는(submission_csv)에 채워넣으려면 갯수가 맞아야한다.
print(test_csv.info())
test_csv = test_csv.fillna(test_csv.mean())
print('test_csv 정보:', test_csv)
print('ㅡㅡㅡㅡㅡㅡ')

x = train_csv.drop(['count'], axis=1)   # axis = 1 : 컬럼 // axis = 0 : 행
print(x)    # [1459 rows x 9 columns] : count 컬럼을 제거

y = train_csv['count']      # count 컬럼만 추출
print(y.shape)  # (1469,)

x_train, x_test, y_train, y_test = train_test_split(
    x,y,
    test_size=0.2, 
    random_state=52
)

# # 이미지 스케일링
# x_train = x_train.astype('float32') / 255.0
# x_test = x_test.astype('float32') / 255.0 

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

print(x_train.shape) #(1167, 9)

#print(dataset.info())
best_optim = ''
best_lr = 0
best_r2 = 0
best_model = None
from tensorflow.keras.optimizers import Adam, Adagrad, SGD, RMSprop
optim = [Adam, Adagrad, SGD, RMSprop]
lr = [0.1,0.01,0.05,0.001,0.0001]

for op in optim:
    for i in lr:
        
        #2. 모델 구성
        model = Sequential()
        model.add(Dense(400, input_dim = 9, activation='relu'))
        model.add(Dense(400, activation='relu'))
        model.add(Dense(300, activation='relu'))
        model.add(Dense(300, activation='relu'))
        model.add(Dense(300, activation='relu'))
        model.add(Dense(50, activation='relu'))
        model.add(Dense(20, activation='relu'))
        model.add(Dense(1))


        #3. 컴파일, 훈련
        model.compile(
            optimizer=op(learning_rate=i),  # ✅ 객체를 그대로 넘김
            loss='mse',
            metrics=['mae']
        )

        start = time.time()
        hist = model.fit(x_train, y_train,epochs= 100, batch_size= 32,verbose=2,validation_split=0.1)#,class_weight=class_weights,)
        end = time.time()
        
        x_pred = model.predict(x_test)
        if not np.isnan(x_pred).any() and not np.isnan(y_test).any():
            r2 = r2_score(y_test, x_pred)
            print(r2)
            if r2 > best_r2:
                best_r2 = r2
                best_optim = f'{op.__name__}'
                best_lr = i
                best_model = model
        else:
            print("NaN detected in prediction or test labels!")
        

print('best_r2:',r2,'best_optim:',best_optim,"best_lr:",best_lr)
print("걸린시간 :",end-start)

# best_r2: -1.3335670370396078 best_optim: <class 'keras.optimizer_v2.adagrad.Adagrad'> best_lr: 0.01
# 걸린시간 : 0.7594513893127441

# 4. 평가, 예측 (최고 성능 모델 기준)
from sklearn.metrics import r2_score, mean_squared_error

loss = best_model.evaluate(x_test, y_test)

results = best_model.predict(x_test).reshape(-1)  # reshape 중요

def RMSE(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

rmse = RMSE(y_test, results)
r2 = r2_score(y_test, results)

print('\n🔍 [최종 결과 - 최고 모델 기준]')
print('Loss (MSE):', loss[0])
print('MAE:', loss[1])
print('RMSE:', rmse)
print('R² Score:', r2)
print(f'\n✅ Best R²: {best_r2}')
print(f'Optimizer: {best_optim}')
print(f'Learning Rate: {best_lr}')

'''
🔍 [최종 결과 - 최고 모델 기준]
Loss (MSE): 1839.27734375
MAE: 27.942726135253906
RMSE: 42.8867970388662
R² Score: 0.7411920279385814

✅ Best R²: 0.7411920279385814
Optimizer: Adagrad
Learning Rate: 0.05
'''