from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPool2D, Dense, Flatten, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os

data = []
labels = []
classes = 10
cur_path = os.getcwd() 


classs = {  
    0: "accordion",
    1: "banjo",
    2: "drum",
    3: "flute",
    4: "guitar",
    5: "harmonica",
    6: "saxophone",
    7: "sitar",
    8: "tabla",
    9: "violin"  
}
i=1

print("Obtaining Images & its Labels..............")
for i in range(classes):
    path = os.path.join(cur_path,'music_instruments/',str(i))
    images = os.listdir(path)

    for a in images:
        try:
            image = Image.open(path + '\\'+ a)
            image = image.resize((30,30))
            image = np.array(image)
            data.append(image)
            labels.append(i)
        except:
            print("Error loading image")
print("Dataset Loaded")

data = np.array(data)
labels = np.array(labels)

print(data.shape, labels.shape)

X_train, X_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, random_state=42)

print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)

y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

def classify(img_file):
    model = load_model('my_model.h5')
    print("Loaded model from disk");
    path2=img_file
    print(path2)
    test_image = Image.open(path2)
    test_image = test_image.resize((30, 30))
    test_image = np.expand_dims(test_image, axis=0)
    test_image = np.array(test_image)
    predict_x=model.predict(test_image)
    result=np.argmax(predict_x,axis=1)
    sign = classs[int(result[0])]       
    print(sign)
    
   

import os
path = 'music_instruments\\test\\'
files = []
for r, d, f in os.walk(path):
   for file in f:
      files.append(os.path.join(r, file))

for f in files:
   classify(f)
   print('\n')