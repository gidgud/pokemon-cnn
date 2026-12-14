import nbformat as nbf

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("# Pokémon-genkendelse med CNN (ResNet50)")

md("## Imports")
code("""
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing import image
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from glob import glob
import urllib.request
import zipfile
import shutil
import json
import os
""")

code("""
print(tf.config.list_physical_devices('GPU'))
""")

md("## Hent data")
code("""
urllib.request.urlretrieve('https://www.kaggle.com/api/v1/datasets/download/lantian773030/pokemonclassification', 'pokemon.zip')
zipfile.ZipFile('pokemon.zip').extractall('.')
source = 'PokemonData'
print(len(os.listdir(source)), 'Pokémon')
""")

md("## Forbered data: fjern filer, der ikke er billeder")
code("""
removed = []
for path in glob(source + '/*/*'):
    if not path.lower().endswith(('.jpg', '.jpeg', '.png')):
        os.remove(path)
        removed.append(path)
print(len(removed), 'filer fjernet')
print(removed)
""")

md("## Forbered data: del i training_set (80 %) og test_set (20 %)")
code("""
trainingFiles = 'training_set'
testFiles = 'test_set'
shutil.rmtree(trainingFiles, ignore_errors=True)
shutil.rmtree(testFiles, ignore_errors=True)

for pokemon in sorted(os.listdir(source)):
    files = sorted(os.listdir(os.path.join(source, pokemon)))
    train, test = train_test_split(files, test_size=0.2, random_state=42)
    for folder, names in [(trainingFiles, train), (testFiles, test)]:
        os.makedirs(os.path.join(folder, pokemon), exist_ok=True)
        for name in names:
            shutil.copy(os.path.join(source, pokemon, name), os.path.join(folder, pokemon, name))

print(len(glob(trainingFiles + '/*/*')), 'træningsbilleder')
print(len(glob(testFiles + '/*/*')), 'testbilleder')
""")

code("""
image_files = glob(trainingFiles + '/*/*')
folders = glob(trainingFiles + '/*')
plt.imshow(image.load_img(np.random.choice(image_files)))
""")

md("## Model")
code("""
IMG = 224

resNet = ResNet50(input_shape=[IMG, IMG, 3], weights='imagenet', include_top=False)
for layer in resNet.layers:
    layer.trainable = False

layers = GlobalAveragePooling2D()(resNet.output)
layers = Dense(256, activation='relu')(layers)
layers = Dropout(0.3)(layers)
layers = Dense(len(folders), activation='softmax')(layers)

model = Model(inputs=resNet.input, outputs=layers)
""")

code("""
model.compile(
    optimizer='adam',
    metrics=['accuracy'],
    loss='sparse_categorical_crossentropy'
)
model.summary()
""")

md("## Billeder ind i modellen")
code("""
trainGen = ImageDataGenerator(
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    preprocessing_function=preprocess_input
)
testGen = ImageDataGenerator(preprocessing_function=preprocess_input)
""")

code("""
training_set = trainGen.flow_from_directory(trainingFiles, target_size=[IMG, IMG],
                                            shuffle=True, batch_size=64, class_mode='sparse')
test_set = testGen.flow_from_directory(testFiles, target_size=[IMG, IMG],
                                       shuffle=False, batch_size=64, class_mode='sparse')
print(training_set.class_indices)
""")

md("## Træn")
code("""
history = model.fit(training_set, validation_data=test_set, epochs=10)
""")

code("""
plt.plot(history.history['accuracy'], label='train')
plt.plot(history.history['val_accuracy'], label='val')
plt.legend(); plt.xlabel('epoch'); plt.ylabel('accuracy'); plt.show()
""")

md("## Forudsig ét billede")
code("""
img = image.load_img(np.random.choice(glob(testFiles + '/*/*')), target_size=(IMG, IMG))
x = preprocess_input(np.expand_dims(image.img_to_array(img), 0))
pred = model.predict(x)[0]
classes = list(training_set.class_indices)
plt.imshow(img); plt.title(f"{classes[pred.argmax()]}  {pred.max():.2f}"); plt.axis('off'); plt.show()
""")

md("## Fine-tuning: træn de sidste 10 ResNet-lag")
code("""
for layer in resNet.layers[-10:]:
    layer.trainable = True
model.compile(optimizer=Adam(1e-5), metrics=['accuracy'], loss='sparse_categorical_crossentropy')
history2 = model.fit(training_set, validation_data=test_set, epochs=5)
""")

code("""
plt.plot(history.history['accuracy'] + history2.history['accuracy'], label='train')
plt.plot(history.history['val_accuracy'] + history2.history['val_accuracy'], label='val')
plt.axvline(len(history.history['accuracy']) - 0.5, color='gray', linestyle='--')
plt.legend(); plt.xlabel('epoch'); plt.ylabel('accuracy'); plt.show()
""")

md("## Evaluer på test_set")
code("""
model.evaluate(test_set)
""")

md("## Gem modellen")
code("""
model.save('pokemon_resnet50.keras')
json.dump(classes, open('classes.json', 'w'))
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
nbf.write(nb, 'pokemon_cnn.ipynb')
print('pokemon_cnn.ipynb skrevet')
