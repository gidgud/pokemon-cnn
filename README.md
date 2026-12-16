# Pokémon-genkendelse med CNN (ResNet50)

Eksamensprojekt i Machine Learning: en CNN, der genkender de 150 første Pokémon ud fra et billede.

- **Datasæt:** [Pokemon Generation One](https://www.kaggle.com/datasets/lantian773030/pokemonclassification) (Kaggle), cirka 6800 billeder af 150 Pokémon
- **Model:** forudtrænet ResNet50 (transfer learning) + Dense(256) + Dropout + Dense(150, softmax)

## Kør i Google Colab

1. Åbn [colab.research.google.com](https://colab.research.google.com/) og upload `pokemon_cnn.ipynb`
2. Vælg **Runtime → Change runtime type → T4 GPU**
3. Vælg **Runtime → Run all**

Notebooken henter selv datasættet og deler det i `training_set` (80 %) og `test_set` (20 %).
