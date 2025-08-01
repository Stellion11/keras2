import numpy as np
from sklearn.datasets import load_diabetes
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.callbacks import ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, accuracy_score
import time
import warnings
warnings.filterwarnings('ignore')

#1. 데이터
x, y = load_diabetes(return_X_y=True)

x_train, x_test, y_train, y_test = train_test_split(
    x, y, random_state=337, train_size=0.8
)

print(x_train.shape, y_train.shape) #(353, 10) (353,)

#2. 모델
def build_model(drop=0.5, optimizer='adam', activation='relu',
                node1 = 128, node2 = 64, node3 = 32, node4 = 16, node5 = 8,
                lr = 0.001):
    inputs = Input(shape=(10,), name='inputs')
    x = Dense(node1, activation=activation, name='hidden1')(inputs)
    x = Dropout(drop)(x)
    x = Dense(node2, activation=activation, name='hidden2')(x)
    x = Dropout(drop)(x)
    x = Dense(node3, activation=activation, name='hidden3')(x)
    x = Dropout(drop)(x)
    x = Dense(node4, activation=activation, name='hidden4')(x)
    x = Dense(node5, activation=activation, name='hidden5')(x)
    outputs = Dense(1, activation='linear', name='outputs')(x)

    model = Model(inputs=inputs, outputs=outputs)

    model.compile(optimizer=optimizer, metrics=['mae'], loss='mse')
    return model

def create_hyperparameter():
    batchs = [32, 16, 8, 1, 64]
    optimizers = ['adam', 'rmsprop', 'adadelta']
    dropouts = [0.2, 0.3, 0.4, 0.5]
    activations = ['relu', 'elu', 'selu', 'linear']
    node1 = [128, 64, 32, 16]
    node2 = [128, 64, 32, 16]
    node3 = [128, 64, 32, 16]
    node4 = [128, 64, 32, 16]
    node5 = [128, 64, 32, 16, 8]
    return {
        'batch_size' : batchs,
        'optimizer' : optimizers,
        'drop' : dropouts,
        'activation' : activations,
        'node1' : node1,
        'node2' : node2,
        'node3' : node3,
        'node4' : node4,
        'node5' : node5,
        }

hyperparameters = create_hyperparameter()
print(hyperparameters)

from sklearn.model_selection import RandomizedSearchCV
from tensorflow.keras.wrappers.scikit_learn import KerasClassifier, KerasRegressor

keras_model = KerasRegressor(build_fn=build_model, verbose=1)
# scikit 형태로 wrapping 한 모델


model = RandomizedSearchCV(keras_model, hyperparameters, cv=5,
                           n_iter=10,
                           verbose=1,
                           )


es = EarlyStopping(monitor='val_loss', mode='min',
                   patience=30, verbose=1,
                   restore_best_weights=True)

rlr = ReduceLROnPlateau(monitor='val_loss', mode='auto',
                        patience=7, verbose=1,
                        factor=0.8,
                        )

# 3. 훈련
start = time.time()
model.fit(x_train, y_train,
          epochs=200,            # ✅ 여기에 명시
          validation_split=0.2,  # 선택 사항
          callbacks=[es, rlr],   # 필요하면 EarlyStopping 등
          verbose=1)
end = time.time()
# Fitting 5 folds for each of 10 candidates, totalling 50 fits

print('최적의 매개변수 : ', model.best_estimator_) # 최적의 파라미터가 출력 됨 (지정한 것 중에 제일 좋은 것)
print('최적의 매개변수 : ', model.best_params_) # 최적의 파라미터가 출력 됨 (전체 중에 제일 좋은 것)

# 4. 평가, 예측
print('best_score : ', model.best_score_)    # train에서 가장 좋은 score 가 나옴

print('model.score : ', model.score(x_test, y_test))

y_pred = model.predict(x_test)
print('r2_score : ', r2_score(y_test, y_pred))
print('time : ', round(end - start, 4), 'seconds')

# 최적의 매개변수 :  <keras.wrappers.scikit_learn.KerasRegressor object at 0x000001C1301D0BE0>
# 최적의 매개변수 :  {'optimizer': 'adam', 'node5': 128, 'node4': 128, 'node3': 128, 'node2': 128, 'node1': 128, 'drop': 0.5, 'batch_size': 32, 'activation': 'relu'}
# r2_score :  0.48248030616737225
# time :  408.8302 seconds