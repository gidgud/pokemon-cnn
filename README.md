# Pokémon-genkendelse med CNN (ResNet50)

Eksamensprojekt i Machine Learning: en CNN, der genkender de 150 første Pokémon ud fra et billede.

- **Datasæt:** [Pokemon Generation One](https://www.kaggle.com/datasets/lantian773030/pokemonclassification) (Kaggle), cirka 6800 billeder af 150 Pokémon
- **Model:** forudtrænet ResNet50 (transfer learning) + Dense(256) + Dropout + Dense(150, softmax)

## Kør på Linux / WSL2 med NVIDIA-GPU

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
jupyter notebook pokemon_cnn.ipynb
```

Notebooken henter selv datasættet og deler det i `training_set` (80 %) og `test_set` (20 %).
