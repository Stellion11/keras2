import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.datasets import load_diabetes
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.callbacks import ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, accuracy_score
from tensorflow.keras.optimizers import Adam, RMSprop, Adadelta
from sklearn.preprocessing import MinMaxScaler, MaxAbsScaler, LabelEncoder # 필요한 스케일러 및 인코더 임포트

import time
import warnings
warnings.filterwarnings('ignore')

#1. 데이터 
path = "C:/Study26/_data/kaggle/otto/"
train = pd.read_csv(path + "train.csv")
test = pd.read_csv(path + "test.csv")
submission = pd.read_csv(path + "sampleSubmission.csv")

# 3. 타겟 및 피처 분리
x = train.drop(columns=["id", "target"])
y = train["target"] # y는 'Class_1', 'Class_2' 등의 문자열
x_test_submission = test.drop(columns=["id"]) # 최종 제출용 테스트 데이터 (id 컬럼 제거)

# 4. 타겟 (y) 인코딩 (문자열 -> 숫자 -> 원-핫 인코딩)
# LabelEncoder로 Class_1 -> 0, Class_2 -> 1 ... Class_9 -> 8로 변환
le = LabelEncoder()
y_encoded = le.fit_transform(y) # y_encoded는 0~8의 정수 값 (총 9개 클래스)

# Keras 모델을 위한 원-핫 인코딩
num_classes = len(le.classes_) # 총 클래스 개수 (9개)
y_keras_encoded = tf.keras.utils.to_categorical(y_encoded, num_classes=num_classes)

# 5. 범주형 문자열 피처 인코딩 
# 모두 수치형입니다.
cat_cols = x.select_dtypes(include='object').columns.tolist()
if cat_cols:
    print(f"[INFO] 범주형 변수 인코딩 대상: {cat_cols}")
    for col in cat_cols:
        x[col], uniques = pd.factorize(x[col])
        x_test_submission[col] = uniques.get_indexer(x_test_submission[col])
else:
    print("[INFO] 범주형 문자열 컬럼 없음") 

# 6. 데이터 분할
# Keras 모델 훈련 시 사용할 훈련/검증 세트 분할
# stratify에는 원-핫 인코딩 전의 y_encoded 써야 함.
x_train, x_val, y_train_encoded, y_val_encoded = train_test_split(
    x, y_keras_encoded, # 원-핫 인코딩된 y 사용
    test_size=0.2, # 훈련 세트에서 20%를 검증 세트로 분리
    random_state=8282,
    stratify=y_encoded, # y_encoded (정수형 레이블)에 stratify 적용
    shuffle=True,
)

print(x_train.shape, y_train_encoded.shape) #(49502, 93) (49502, 9)

input_dim = x_train.shape[1]

#2. 모델
def build_model(drop=0.5, optimizer='adam', activation='relu',
                node1 = 128, node2 = 64, node3 = 32, node4 = 16, node5 = 8,
                lr = 0.001):
    inputs = Input(shape=(93, ), name='inputs')
    x = Dense(node1, activation=activation, name='hidden1')(inputs)
    x = Dropout(drop)(x)
    x = Dense(node2, activation=activation, name='hidden2')(x)
    x = Dropout(drop)(x)
    x = Dense(node3, activation=activation, name='hidden3')(x)
    x = Dropout(drop)(x)
    x = Dense(node4, activation=activation, name='hidden4')(x)
    x = Dense(node5, activation=activation, name='hidden5')(x)
    outputs = Dense(9, activation='softmax', name='outputs')(x)

    model = Model(inputs=inputs, outputs=outputs)

    # 🔧 옵티마이저 인스턴스화 (lr 반영)
    if optimizer == 'adam':
        opt = Adam(learning_rate=lr)
    elif optimizer == 'rmsprop':
        opt = RMSprop(learning_rate=lr)
    elif optimizer == 'adadelta':
        opt = Adadelta(learning_rate=lr)
    else:
        raise ValueError("지원되지 않는 optimizer")

    model.compile(optimizer=optimizer, metrics=['accuracy'], loss='categorical_crossentropy')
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

# keras_model = KerasRegressor(build_fn=build_model, verbose=1)
keras_model = KerasClassifier(build_fn=build_model, verbose=1)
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
model.fit(x_train, y_train_encoded,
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
print('model.score : ', model.score(x_val, y_val_encoded))

y_pred = model.predict(x_val)
y_val_labels = np.argmax(y_val_encoded, axis=1)
y_pred_labels = model.predict(x_val)

# print('r2_score : ', r2_score(y_test, y_pred))
print('acc_score : ', accuracy_score(y_val_encoded, y_pred_labels))
print('time : ', round(end - start, 4), 'seconds')

# 최적의 매개변수 :  <keras.wrappers.scikit_learn.KerasRegressor object at 0x000001C1301D0BE0>
# 최적의 매개변수 :  {'optimizer': 'adam', 'node5': 128, 'node4': 128, 'node3': 128, 'node2': 128, 'node1': 128, 'drop': 0.5, 'batch_size': 32, 'activation': 'relu'}
# r2_score :  0.48248030616737225
# time :  408.8302 seconds