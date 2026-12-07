# DeepBowel: classificazione di patologie intestinali da immagini endoscopiche

![Python](https://img.shields.io/badge/python-3.10-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![TensorFlow](https://img.shields.io/badge/TensorFlow-%23FF6F00.svg?style=for-the-badge&logo=TensorFlow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-%23D00000.svg?style=for-the-badge&logo=Keras&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Google Colab](https://img.shields.io/badge/Colab-F9AB00?style=for-the-badge&logo=googlecolab&color=525252)

Reti neurali convoluzionali per riconoscere in immagini di colonscopia tre classi: **mucosa sana**, **colite ulcerosa** e **polipi**. Il progetto confronta tre approcci: una **CNN residua costruita da zero**, il **transfer learning** con VGG16, VGG19 ed EfficientNetV2S (con e senza fine tuning) e un classificatore **SVM** applicato alle feature estratte da una CNN. Le decisioni dei modelli sono spiegate con **Grad-CAM**.

> *Deep learning project classifying colonoscopy images (normal, ulcerative colitis, polyps). It compares a custom residual CNN, transfer learning with VGG16/VGG19/EfficientNetV2S and a CNN+SVM hybrid, and uses Grad-CAM for explainability. Best result: 99.5% test accuracy.*

📄 [Presentazione del progetto (PDF)](docs/DeepBowel_Presentazione.pdf)

<p align="center"><img src="img/classi.png" alt="Un esempio per ogni classe" width="820"></p>

## Indice

- [Highlights](#highlights)
- [Dataset](#dataset)
- [Pre-processing](#pre-processing)
- [Modelli](#modelli)
- [Risultati](#risultati)
- [Spiegabilità (Grad-CAM)](#spiegabilità-grad-cam)
- [Come eseguire i notebook](#come-eseguire-i-notebook)
- [Struttura del repository](#struttura-del-repository)
- [Autori](#autori)

## Highlights

- **99,5% di accuratezza** sul test set con EfficientNetV2S + fine tuning, e anche con EfficientNetV2S come estrattore di feature + SVM.
- **CNN custom** con blocchi residui e convoluzioni separabili (stile Xception): 95,8% di accuratezza senza pesi pre-addestrati.
- **Tuning degli iperparametri** con Keras Tuner (Hyperband) per le reti e GridSearch con cross-validation per la SVM.
- **Analisi degli artefatti del dataset**: il riquadro verde dell'endoscopio compare nel 99,9% delle immagini sane e quasi mai nei polipi, e può essere usato dal modello come scorciatoia. Il pre-processing lo rimuove.
- **Data augmentation** interna al modello (layer Keras) o esterna (immagini generate prima dell'addestramento), selezionabile da parametro.

## Dataset

[Curated Colon Dataset for Deep Learning](https://www.kaggle.com/datasets/francismon/curated-colon-dataset-for-deep-learning) (Kaggle), costruito a partire da [Kvasir](https://datasets.simula.no/kvasir/) e HyperKvasir. Usiamo **4.500 immagini RGB** di tre classi bilanciate:

| Split | Immagini |
|---|:---:|
| Training | 2.400 |
| Validation | 1.500 |
| Test | 600 |

Il notebook scarica il dataset in automatico da Google Drive con `gdown`.

## Pre-processing

Le immagini originali (circa 700×500 px) contengono artefatti che non hanno valore diagnostico: il **riquadro verde** che indica la posizione dell'endoscopio, i **margini neri** e le sovrimpressioni di testo. La loro distribuzione è molto sbilanciata tra le classi:

<p align="center">
  <img src="img/esempio-originale.png" alt="Immagine originale con riquadro verde" width="300">
  <img src="img/artefatti.png" alt="Distribuzione degli artefatti per classe" width="440">
</p>

La pipeline, attivabile con il parametro `Preprocessing`:

1. **Resize** a 224×224 (`resize_cover`, mantiene le proporzioni).
2. **Rimozione del riquadro verde**, coperto di nero nella sua posizione fissa.
3. **Crop centrale** a 150×150 per eliminare i margini.

## Modelli

| Approccio | Notebook | Descrizione |
|---|---|---|
| CNN custom | [`02_CNN_Custom`](notebooks/02_CNN_Custom.ipynb) | Conv2D iniziale, blocchi residui con BatchNorm, ReLU, SeparableConv2D e MaxPooling, poi GlobalAveragePooling, Dropout e Dense softmax |
| Transfer learning | [`03_Modelli_Pre-addestrati`](notebooks/03_Modelli_Pre-addestrati.ipynb) | VGG16, VGG19 ed EfficientNetV2S con pesi ImageNet e testa densa riaddestrata. Con il fine tuning si sbloccano gli ultimi N layer (8 per VGG16, 15 per VGG19, 40 per EfficientNetV2S) |
| CNN + SVM | [`04_CNN_SVM`](notebooks/04_CNN_SVM.ipynb) | La CNN custom o EfficientNetV2S fanno da estrattori di feature, la classificazione è affidata a una SVM (scikit-learn) |

Tutte le reti usano un learning rate con decadimento esponenziale. Gli iperparametri migliori trovati con il tuning sono già impostati come default in [`shared_utilities.py`](notebooks/shared_utilities.py).

## Risultati

Test set di 600 immagini (200 per classe), con pre-processing.

| Modello | Accuratezza | Loss | Recall | Precisione | F1 (macro) |
|---|:---:|:---:|:---:|:---:|:---:|
| CNN custom | 0.958 | 0.140 | 0.955 | 0.960 | 0.958 |
| VGG16 | 0.983 | 0.188 | 0.983 | 0.983 | 0.983 |
| VGG16 + fine tuning | 0.995 | 0.188 | 0.995 | 0.995 | 0.992 |
| VGG19 | 0.987 | 0.173 | 0.985 | 0.987 | 0.987 |
| VGG19 + fine tuning | 0.990 | 0.145 | 0.990 | 0.990 | 0.990 |
| EfficientNetV2S | 0.947 | 0.181 | 0.945 | 0.947 | 0.947 |
| **EfficientNetV2S + fine tuning** | **0.995** | **0.079** | **0.995** | **0.995** | **0.995** |
| SVM su feature CNN custom | 0.963 | – | 0.963 | 0.963 | 0.963 |
| **SVM su feature EfficientNetV2S** | **0.995** | – | **0.995** | **0.995** | **0.995** |

<p align="center">
  <img src="img/confusione-effnet-ft.png" alt="Matrice di confusione EfficientNetV2S con fine tuning" width="400">
  <img src="img/training-cnn-custom.png" alt="Curve di accuratezza della CNN custom" width="400">
</p>

<p align="center"><img src="img/svm-effnet.png" alt="Risultati SVM su feature EfficientNetV2S" width="820"></p>

## Spiegabilità (Grad-CAM)

Grad-CAM evidenzia le regioni dell'immagine che pesano di più sulla decisione. Con EfficientNetV2S e fine tuning l'attenzione cade sulle lesioni (polipo, aree infiammate):

<p align="center"><img src="img/gradcam-effnet.png" alt="Grad-CAM EfficientNetV2S" width="820"></p>

Nella CNN custom, invece, per la classe *normal* l'attenzione cade sull'angolo in basso a sinistra, dove si trovava il riquadro verde. Anche dopo averlo coperto, la sua presenza resta un indizio legato alla classe. Per questo i risultati vanno letti con cautela: per una valutazione clinica servirebbe un dataset senza artefatti.

<p align="center"><img src="img/gradcam-cnn-custom.png" alt="Grad-CAM CNN custom" width="820"></p>

## Come eseguire i notebook

I notebook sono pensati per **Google Colab** con GPU (T4 o L4).

1. Copia la cartella [`notebooks/`](notebooks) su Google Drive in `MyDrive/DeepBowel Project`. Se scegli un altro nome, aggiorna il parametro `DRIVE_PATH` nel notebook.
2. *(Opzionale)* Per usare i modelli già addestrati senza riaddestrarli, scarica la cartella dei [pesi, history e log di tuning](https://drive.google.com/drive/folders/15BteR-K6qNMcSFSh5vpzJHlzjnFSW4jN?usp=sharing) e mettila in `MyDrive/Modelli_CNN_BACKUP`.
3. Apri un notebook con il badge *Open in Colab* in cima, imposta i parametri nel form (`Preprocessing`, `DYNAMIC_DA`, `Fine_Tuning`, `Type_Model`, `Carica_modello`) ed esegui tutte le celle.

Per l'esecuzione in locale: `pip install -r requirements.txt`. Le celle `drive.mount` e i percorsi `/content/...` vanno adattati.

## Struttura del repository

```
DeepBowel/
├── notebooks/
│   ├── 01_Analisi_Dataset.ipynb          # Distribuzione delle classi e degli artefatti
│   ├── 02_CNN_Custom.ipynb               # CNN residua da zero, tuning, Grad-CAM
│   ├── 03_Modelli_Pre-addestrati.ipynb   # VGG16, VGG19, EfficientNetV2S (+ fine tuning)
│   ├── 04_CNN_SVM.ipynb                  # Feature CNN + classificatore SVM
│   └── shared_utilities.py               # Pre-processing, caricamento modelli, grafici, Grad-CAM
├── docs/DeepBowel_Presentazione.pdf
├── img/                                  # Immagini del README
└── requirements.txt
```

## Autori

Progetto di gruppo **DeepBowel Innovators** per il corso di *Deep Learning*, Corso di Laurea in Informatica Applicata e Data Analytics (IADA), Università degli Studi di Cagliari:

- **Davide Senette** ([@postalino](https://github.com/postalino))
- **Gabriele Demurtas**
- **Chiara Scalas**
