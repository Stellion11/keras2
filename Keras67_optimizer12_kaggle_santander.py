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
from sklearn.metrics import r2_score, accuracy_score
import time
import tensorflow as tf

# 1.데이터
path = './_data/kaggle/santander/'
train_csv = pd.read_csv(path + 'train.csv', index_col=0)
test_csv = pd.read_csv(path + 'test.csv', index_col=0)
submission_csv = pd.read_csv(path + 'sample_submission.csv', index_col=0)

x = train_csv.drop(['target'], axis=1)
y = train_csv['target']

#  shape 확인
print(train_csv.shape)          # (652, 9)
print(test_csv.shape)           # (116, 8)
print(submission_csv.shape)     # (116, 2)

x_train, x_test, y_train, y_test = train_test_split(
    x,y,
    test_size=0.2,
    random_state=82,
    shuffle=True,
)

from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, MaxAbsScaler
scaler_minmax = MinMaxScaler()
scaler_std = StandardScaler()
scaler_rob = RobustScaler()
scaler_maxabs = MaxAbsScaler()

x_train = scaler_rob.fit_transform(x_train)
x_test = scaler_rob.transform(x_test)

print(x_train.shape) #(160000, 200)

input_dim = x.shape[1]

#print(dataset.info())
best_optim = ''
best_lr = 0
# best_r2 = 0
best_acc = 0
best_model = None
from tensorflow.keras.optimizers import Adam, Adagrad, SGD, RMSprop
optim = [Adam, Adagrad, SGD, RMSprop]
lr = [0.1,0.01,0.05,0.001,0.0001]

for op in optim:
    for i in lr:
        
        #2. 모델 구성
        model = Sequential()
        model.add(Dense(16, input_dim = input_dim, activation='relu'))
        model.add(Dense(16, activation='relu'))
        model.add(Dense(8, activation='relu'))
        model.add(Dense(4, activation='relu'))
        model.add(Dense(1, activation='sigmoid'))


        #3. 컴파일, 훈련
        model.compile(
            optimizer=op(learning_rate=i),  # ✅ 객체를 그대로 넘김
            loss='binary_crossentropy',
            metrics=['accuracy']
        )

        start = time.time()
        hist = model.fit(x_train, y_train, epochs= 10, batch_size= 32, verbose=2, validation_split=0.1)#,class_weight=class_weights,)
        end = time.time()
        
        x_pred = model.predict(x_test).reshape(-1)
        y_pred_label = (x_pred > 0.5).astype(int)  

        if not np.isnan(x_pred).any() and not np.isnan(y_test).any():
            # r2 = r2_score(y_test, x_pred)
            acc = accuracy_score(y_test, y_pred_label)
            # print(r2)
            print(acc)
            # if r2 > best_r2: 
            if acc > best_acc:
                # best_r2 = r2
                best_acc = acc
                best_optim = f'{op.__name__}'
                best_lr = i
                best_model = model
        else:
            print("NaN detected in prediction or test labels!")
        

# print('best_r2:',r2,'best_optim:',best_optim,"best_lr:",best_lr)
print('best_acc:',best_acc,'best_optim:',best_optim,"best_lr:",best_lr)
print("걸린시간 :",end-start)

# best_r2: -1.3335670370396078 best_optim: <class 'keras.optimizer_v2.adagrad.Adagrad'> best_lr: 0.01
# 걸린시간 : 0.7594513893127441

# 4. 평가, 예측 (최고 성능 모델 기준)
from sklearn.metrics import r2_score, mean_squared_error

loss, acc = best_model.evaluate(x_test, y_test)
y_pred = best_model.predict(x_test).reshape(-1)
y_pred_label = (y_pred > 0.5).astype(int)  # sigmoid 출력 → 이진화

from sklearn.metrics import accuracy_score, f1_score
acc_score = accuracy_score(y_test, y_pred_label)
f1 = f1_score(y_test, y_pred_label)

print('\n🔍 [최종 결과 - 최고 모델 기준]')
print('Loss (binary crossentropy):', loss)
print('Accuracy:', acc_score)
print('F1 Score:', f1)
print(f'✅ Best Optimizer: {best_optim}')
print(f'✅ Best Learning Rate: {best_lr}')

'''
🔍 [최종 결과 - 최고 모델 기준]
Loss (binary crossentropy): 0.24157468974590302
Accuracy: 0.912625
F1 Score: 0.4034818228366616
✅ Best Optimizer: SGD
✅ Best Learning Rate: 0.05
'''