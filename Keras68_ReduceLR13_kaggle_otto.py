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
from sklearn.preprocessing import MinMaxScaler, MaxAbsScaler, LabelEncoder # 필요한 스케일러 및 인코더 임포트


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

#2. 모델 구성
model = Sequential()
model.add(Dense(128, input_dim = input_dim, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(16, activation='relu'))
model.add(Dense(8, activation='relu'))
model.add(Dense(9, activation='softmax'))


#3. 컴파일, 훈련
model.compile(loss='categorical_crossentropy', optimizer=Adam(learning_rate=0.01),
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
hist = model.fit(x_val, y_train_encoded,epochs= 500, batch_size= 32,
                 verbose=1,
                 validation_split=0.15,
                 callbacks= [es, rlr])#,class_weight=class_weights,)
end = time.time()

#4. 평가, 예측
results = model.evaluate(x_val, y_val_encoded)
print("loss : ", results[0]) 
print("acc  : ", results[1]) 

y_pred = model.predict(x_val)
y_pred_class = np.argmax(y_pred, axis=1)
y_test_class = np.argmax(y_val_encoded, axis=1)

# 분류 지표
acc = accuracy_score(y_test_class, y_pred_class)
f1 = f1_score(y_test_class, y_pred_class, average='macro')

# 출력
print("✅ accuracy :", acc)
print("✅ F1 Score :", f1)
print(f"⏱️ 걸린시간 : {end-start:.2f}초")


# ✅ accuracy : 0.2605042016806723
# ✅ F1 Score : 0.04592592592592593
# ⏱️ 걸린시간 : 11.18초