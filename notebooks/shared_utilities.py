#********************* LIBRERIE ****************************#
import os
import gdown
import random
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from tf_keras_vis.gradcam import Gradcam
from tf_keras_vis.utils.scores import CategoricalScore
from PIL import Image
from resizeimage import resizeimage
from sklearn.metrics import confusion_matrix
import cv2
from tensorflow.keras.models import load_model
import pickle

# Import specifici per preprocessing
from tensorflow.keras.applications.vgg16 import preprocess_input as vgg_preprocess_input
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess_input


#********** COSTANTI GLOBALI *****************#
IMAGE_WIDTH = 150 
IMAGE_HEIGHT = 150 

#**************** FUNZIONI GENERALI  *****************#

# Funzione per impostare il seme random per garantire la riproducibilità
def set_random_seed(SEED):
    tf.random.set_seed(SEED)   # Imposta il seme random per TensorFlow
    np.random.seed(SEED)       # Imposta il seme random per NumPy
    random.seed(SEED)          # Imposta il seme random per il modulo random di Python

# Funzione per scaricare il dataset da Google Drive
def download_dataset():
    file_id = '1uIYzNy1-5xGljI5t99eX2mxDP3OTI8Ba'     # ID del file su Google Drive

    url = f'https://drive.google.com/uc?id={file_id}' # Costruisce l'URL per il download

    output = 'dataset.zip'                            # Nome da assegnare al dataset scaricato

    gdown.download(url, output, quiet=False)          # Scarica il file da Google Drive
    
    print(f"Dataset scaricato e salvato come {output}!")

# Funzione per selezionare un'immagine casuale da una directory specifica
def select_random_image(class_dir):
    image_files = os.listdir(class_dir)             # crea una lista dei file prersenti nella cartella
    random_image = random.choice(image_files)            # Seleziona un file casuale dalla cartella
    img_path = os.path.join(class_dir, random_image)   # Costruisce il percorso completo dell'immagine selezionata

    return img_path                                    # Restituisce il percorso dell'immagine selezionata

#************************ PRE-PROCESSING ***********************************#

def resize_images(image_folder, output_folder, target_size):
    # Crea la directory per le immagini ridimensionate se non esiste
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Itera attraverso tutte le directory (classi) nell'input folder
    for image_name in os.listdir(image_folder):
        
        # Percorso della cartella della classe specifica in input
        class_input_folder = os.path.join(image_folder, image_name)

        # Percorso della cartella della classe specifica nell'output folder
        class_output_folder = os.path.join(output_folder, image_name)

        # Crea la directory della classe per le immagini ridimensionate se non esiste
        if not os.path.exists(class_output_folder):
            os.makedirs(class_output_folder)

        # Itera attraverso ogni immagine nella cartella della classe
        for image_name in os.listdir(class_input_folder):
            image_path = os.path.join(class_input_folder, image_name) # Percorso completo dell'immagine
            if os.path.isfile(image_path):  # Verifica se è un file
                print(f"Processing image: {image_path}")  #stampa il percorso dell'immagine che si sta processando
                with open(image_path, 'r+b') as f:  # Apre l'immagine
                    with Image.open(f) as image:
                        cover = resizeimage.resize_cover(image, target_size)  # Ridimensiona l'immagine alla dimensione target
                        output_image_path = os.path.join(class_output_folder, image_name)  # Percorso completo per salvare l'immagine ridimensionata
                        print(f"Saving resized image to: {output_image_path}")  # Debug: stampa il percorso dove sarà salvata l'immagine ridimensionata
                        cover.save(output_image_path, image.format)  # Salva l'immagine ridimensionata nel percorso specificato


# Funzione per convertire un colore esadecimale in RGB
def hex_to_rgb(hex):
    hex = hex.lstrip('#')  # Rimuove il carattere '#' dall'inizio della stringa esadecimale
    return tuple(int(hex[i:i+2], 16) for i in (0, 2, 4))  # Converte ogni coppia di caratteri esadecimali in un numero decimale RGB

# Funzione per rimuovere il quadrato verde dall'immagine
def delete_green_square(path_image, image_folder):
    # Carica l'immagine
    image = Image.open(path_image)

    # Definisci le coordinate del quadrato verde da rimuovere
    x_min, x_max, y_min, y_max = 0, 71, 148, 223

    # Converti l'immagine in modalità RGB
    image = image.convert('RGB')

    # Definisci il nuovo colore per sostituire il quadrato verde
    new_color = hex_to_rgb('#000000') # Colore nero

    # Scorri l'immagine pixel per pixel nelle coordinate definite
    for y in range(y_min, y_max):
        for x in range(x_min, x_max):
            # Sostituisci il colore del pixel con il nuovo colore
            image.putpixel((x, y), new_color)

    # Salva l'immagine modificata
    image.save(path_image)


# Funzione per preprocessare le immagini rimuovendo il quadrato verde
def Pre_proc_images(image_folder):
    for image_name in os.listdir(image_folder):
        # Percorso della cartella della classe specifica in input
        class_input_folder = os.path.join(image_folder, image_name)

        # Per ogni immagine della cartella la ridimensiona e la salva nella nuova cartella
        for image_name in os.listdir(class_input_folder):
            image_path = os.path.join(class_input_folder, image_name)
            if os.path.isfile(image_path):  # Verifica se il percorso è un file
                print(f"Processing image: {image_path}")  # Stampa il percorso dell'immagine che si sta processando
                delete_green_square(image_path, class_input_folder)  # Rimuove il quadrato verde dall'immagine
              

# Definizione della sequenza di trasformazioni di data augmentation come modello sequenziale
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),       # Capovolgimento casuale delle immagini sull'asse orizzontale
    tf.keras.layers.RandomRotation(0.1),            # Rotazione casuale delle immagini fino a un massimo di 10%
    tf.keras.layers.RandomZoom(0.2),                # Zoom casuale delle immagini fino a un massimo del 20%
    tf.keras.layers.RandomTranslation(0.1, 0.1)     # Traslazione casuale delle immagini fino al 10% dell'altezza o larghezza
])


# Funzione per applicare la data augmentation a un dataset
def data_augmentation_function(dataset, N_DA_FORIMAGE=5):
    augmented_dataset = dataset.map(lambda x, y: (
        tf.concat([x] + [data_augmentation(x) for _ in range(N_DA_FORIMAGE)], axis=0),  # Applica data augmentation N_DA_FORIMAGE volte
        tf.concat([y] * (N_DA_FORIMAGE + 1), axis=0)  # Duplica le etichette corrispondenti
    ))

    return augmented_dataset


def crop(image, crop_size):
    """
    Ritaglia l'immagine al centro con le dimensioni specificate.
    """
    h, w = image.shape[:2]  # Ottiene le dimensioni dell'immagine
    top = (h - crop_size) // 2  # Calcola la coordinata y per iniziare il ritaglio
    left = (w - crop_size) // 2  # Calcola la coordinata x per iniziare il ritaglio
    cropped_image = image[top:top+crop_size, left:left+crop_size]  # Ritaglia l'immagine
    return cropped_image  # Restituisce l'immagine ritagliata

def crop_images(image_folder, output_folder, target_size):
    # Crea la directory per le immagini ritagliate se non esiste
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Itera attraverso tutte le directory (classi) nella cartella di input
    for image_name in os.listdir(image_folder):
        
        # Percorso della cartella della classe specifica in input
        class_input_folder = os.path.join(image_folder, image_name)

        # Percorso della cartella della classe specifica nell'output folder
        class_output_folder = os.path.join(output_folder, image_name)

        # Crea la directory della classe per le immagini ritagliate se non esiste
        if not os.path.exists(class_output_folder):
            os.makedirs(class_output_folder)

        # Itera attraverso ogni immagine nella cartella della classe
        for image_name in os.listdir(class_input_folder):
            image_path = os.path.join(class_input_folder, image_name)  # Percorso completo dell'immagine
            if os.path.isfile(image_path):  # Verifica se è un file
                print(f"Processing image: {image_path}")  # Stampa il percorso dell'immagine che si sta processando
                with open(image_path, 'r+b') as f:  # Apre l'immagine
                    with Image.open(f) as image:
                        output_image_path = os.path.join(class_output_folder, image_name)  # Percorso completo per salvare l'immagine ritagliata
                        image = cv2.imread(image_path)  # Carica l'immagine
                        cropped_image = crop(image, target_size)  # Ritaglia l'immagine

                        # Salva l'immagine ritagliata
                        cv2.imwrite(output_image_path, cropped_image)


#********************* Gestione Definizione Modello *************************#
def load_OR_set_Model(Type_Model,Preprocessing,Carica_modello, Fine_Tuning = None, DYNAMIC_DA = None):
    # Controlla il tipo di modello selezionato
    if Type_Model == 'vgg16':
        # Se è abilitato il fine tuning
        if Fine_Tuning:
            # Se è abilitato il preprocessing
            if Preprocessing:
                # Definisce il percorso del modello e della cronologia con fine tuning e preprocessing
                model_path = "/content/drive/MyDrive/Modelli_CNN_BACKUP/VGG16/Weights/model_VGG16_Tuning.keras"
                path_history = '/content/drive/MyDrive/Modelli_CNN_BACKUP/VGG16/History/history_model_vgg16_Tuning.pkl'
            else:
                # Definisce il percorso del modello e della cronologia con fine tuning senza preprocessing
                model_path = "/content/drive/MyDrive/Modelli_CNN_BACKUP/VGG16/Weights/model_VGG16_Tuning_NO_Prep.keras"
                path_history = '/content/drive/MyDrive/Modelli_CNN_BACKUP/VGG16/History/history_model_vgg16_Tuning_NO_Prep.pkl'

            # Se non si carica il modello, definisce i migliori parametri di addestramento dopo il tuning
            if Carica_modello is False:
                beste_params = {'first_dense': 128, 'first_Dropout': 0.4, 'second_Dropout': 0.4, 'unfrozen_layers': 8, 'learning_rate': 0.00005}
        else:
            # Se non è abilitato il fine tuning
            if Preprocessing:
                # Definisce il percorso del modello e della cronologia senza fine tuning ma con preprocessing
                model_path = "/content/drive/MyDrive/Modelli_CNN_BACKUP/VGG16/Weights/model_VGG16.keras"
                path_history = '/content/drive/MyDrive/Modelli_CNN_BACKUP/VGG16/History/history_model_vgg16.pkl'
            else:
                # Definisce il percorso del modello e della cronologia senza fine tuning e senza preprocessing
                model_path = "/content/drive/MyDrive/Modelli_CNN_BACKUP/VGG16/Weights/model_VGG16_NO_Pre.keras"
                path_history = '/content/drive/MyDrive/Modelli_CNN_BACKUP/VGG16/History/history_model_vgg16_NO_Pre.pkl'

            # Se non si carica il modello, definisce i migliori parametri di addestramento dopo il tuning
            if Carica_modello is False:
                beste_params = {'first_dense': 128, 'first_Dropout': 0.4, 'second_Dropout': 0.3, 'learning_rate': 0.001}

    elif Type_Model == 'vgg19':
        # Stessa logica per il modello VGG19
        if Fine_Tuning:
            if Preprocessing:
                model_path = "/content/drive/MyDrive/Modelli_CNN_BACKUP/VGG19/Weights/model_VGG19_Tuning.keras"
                path_history = '/content/drive/MyDrive/Modelli_CNN_BACKUP/VGG19/History/history_model_vgg19_Tuning.pkl'
            else:
                model_path = "/content/drive/MyDrive/Modelli_CNN_BACKUP/VGG19/Weights/model_VGG19_Tuning_NO_Pre.keras"
                path_history = '/content/drive/MyDrive/Modelli_CNN_BACKUP/VGG19/History/history_model_vgg19_Tuning_NO_Pre.pkl'

            if Carica_modello is False:
                beste_params = {'first_dense': 96, 'first_Dropout': 0.4, 'second_Dropout': 0.3, 'unfrozen_layers': 15, 'learning_rate': 5e-05}

        else:
            if Preprocessing:
                model_path = "/content/drive/MyDrive/Modelli_CNN_BACKUP/VGG19/Weights/model_VGG19.keras"
                path_history = '/content/drive/MyDrive/Modelli_CNN_BACKUP/VGG19/History/history_model_vgg19.pkl'
            else:
                model_path = "/content/drive/MyDrive/Modelli_CNN_BACKUP/VGG19/Weights/model_VGG19_NO_Pre.keras"
                path_history = '/content/drive/MyDrive/Modelli_CNN_BACKUP/VGG19/History/history_model_vgg19_NO_Pre.pkl'

            if Carica_modello is False:
                beste_params = {'first_dense': 128, 'first_Dropout': 0.4, 'second_Dropout': 0.3, 'learning_rate': 0.001}

    elif Type_Model == 'eff_net':
        # Stessa logica per il modello EfficientNet
        if Fine_Tuning:
            if Preprocessing:
                model_path = "/content/drive/MyDrive/Modelli_CNN_BACKUP/EFF_NET/Weights/model_Eff_Net_Tuning.keras"
                path_history = '/content/drive/MyDrive/Modelli_CNN_BACKUP/EFF_NET/History/model_Eff_Net_Tuning.pkl'
            else:
                model_path = "/content/drive/MyDrive/Modelli_CNN_BACKUP/EFF_NET/Weights/model_Eff_Net_Tuning_NO_Pre.keras"
                path_history = '/content/drive/MyDrive/Modelli_CNN_BACKUP/EFF_NET/History/model_Eff_Net_Tuning_NO_Pre.pkl'

            if Carica_modello is False:
                beste_params = {'first_dense': 96, 'second_dense': 64, 'third_dense': 128, 'first_Dropout': 0.3, 'second_Dropout': 0.2, 'third_Dropout': 0.2, 'unfrozen_layers': 40, 'learning_rate': 0.001}

        else:
            if Preprocessing:
                model_path = "/content/drive/MyDrive/Modelli_CNN_BACKUP/EFF_NET/Weights/model_Eff_Net.keras"
                path_history = '/content/drive/MyDrive/Modelli_CNN_BACKUP/EFF_NET/History/model_Eff_Net.pkl'
            else:
                model_path = "/content/drive/MyDrive/Modelli_CNN_BACKUP/EFF_NET/Weights/model_Eff_Net_NO_Pre.keras"
                path_history = '/content/drive/MyDrive/Modelli_CNN_BACKUP/EFF_NET/History/model_Eff_Net_NO_Pre.pkl'

            if Carica_modello is False:
                beste_params = {'first_dense': 32, 'second_dense': 96, 'third_dense': 128, 'first_Dropout': 0.2, 'second_Dropout': 0.2, 'third_Dropout': 0.2, 'learning_rate': 0.001}
    
    elif Type_Model == 'cnn_custom':
        # Stessa logica per il modello personalizzato (cnn_custom)
        if DYNAMIC_DA:
            if Preprocessing:
                model_path = "/content/drive/MyDrive/Modelli_CNN_BACKUP/CNN_CUSTOM/Weights/model_Custom_DA_INT_Prep.keras"
                path_history = '/content/drive/MyDrive/Modelli_CNN_BACKUP/CNN_CUSTOM/History/history_Custom_DA_INT_Prep.pkl'
            else:
                model_path = "/content/drive/MyDrive/Modelli_CNN_BACKUP/CNN_CUSTOM/Weights/model_Custom_DA_INT.keras"
                path_history = '/content/drive/MyDrive/Modelli_CNN_BACKUP/CNN_CUSTOM/History/history_Custom_DA_INT.pkl'

            if Carica_modello is False:
                beste_params = {'first_dense': 96, 'first_Dropout': 0.4,'second_Dropout': 0.2, 'filter_config': 0, 'learning_rate': 0.005}
        else:
            if Preprocessing:
                model_path = "/content/drive/MyDrive/Modelli_CNN_BACKUP/CNN_CUSTOM/Weights/model_Custom_DA_EST_Prep.keras"
                path_history = '/content/drive/MyDrive/Modelli_CNN_BACKUP/CNN_CUSTOM/History/history_Custom_DA_EST_Prep.pkl'
            else:
                model_path = "/content/drive/MyDrive/Modelli_CNN_BACKUP/CNN_CUSTOM/Weights/model_Custom_DA_EST.keras"
                path_history = '/content/drive/MyDrive/Modelli_CNN_BACKUP/CNN_CUSTOM/History/history_Custom_DA_EST.pkl'

            if Carica_modello is False:
                beste_params = {'first_dense': 32, 'first_Dropout': 0.2,'second_Dropout': 0.2, 'filter_config': 3, 'learning_rate': 0.001}

    # Se dobbiamo scaricare il modello
    if Carica_modello:
        # Carica il modello dal percorso specificato
        model = load_model(model_path, safe_mode=False)

        # Ricarica la storia del modello
        with open(path_history, 'rb') as file:
            history = pickle.load(file)

        # Controlla se il modello è stato caricato correttamente
        if model is None:
            raise ValueError("ERRORE! IL MODELLO SELEZIONATO NON ESISTE")

        # Restituisce il modello e la sua cronologia
        return model, history
    # Se dobbiamo addestrare il modello
    else:
        # Restituisce i migliori parametri per l'addestramento e i percorsi di salvataggio del modello e della cronologia
        return beste_params, model_path, path_history


#********************* PLOT *************************#

# Funzione per visualizzare la prima immagine di ogni directory
def display_first_images_from_directory(directory_path):
    class_names = sorted(os.listdir(directory_path))  # Ottiene e ordina i nomi delle classi
    class_images = {}  # Dizionario per memorizzare le prime immagini di ogni classe

    for class_name in class_names:
        class_dir = os.path.join(directory_path, class_name)  # Costruisce il percorso della directory di classe
        if os.path.isdir(class_dir):  # Verifica se è una directory
            first_image = sorted(os.listdir(class_dir))[0]  # Prende la prima immagine nella directory
            img_path = os.path.join(class_dir, first_image)  # Costruisce il percorso completo dell'immagine
            class_images[class_name] = img_path  # Aggiunge l'immagine al dizionario

    # Visualizza le immagini
    fig, ax = plt.subplots(nrows=1, ncols=len(class_images), figsize=(15, 7)) 
    for i, (class_name, img_path) in enumerate(class_images.items()):
        img = tf.keras.utils.load_img(img_path) 
        ax[i].imshow(img)  
        ax[i].set_title(class_name)  
        ax[i].axis("off")  

    plt.show() 


# Funzione per plottare accuratezza e perdita durante l'addestramento
def plot_accuracy_loss_training_model(history):
    if isinstance(history, dict):
        acc = history['accuracy']
        val_acc = history['val_accuracy']
        loss = history['loss']
        val_loss = history['val_loss']
    else:  # Presume che sia un oggetto di tipo History
        acc = history.history['accuracy']
        val_acc = history.history['val_accuracy']
        loss = history.history['loss']
        val_loss = history.history['val_loss']

    epochs = range(1, len(acc) + 1)  # Definisce le epoche

    # Plot dell'accuratezza
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, acc, 'bo', label='Accuratezza di addestramento')  
    plt.plot(epochs, val_acc, 'b', label='Accuratezza di validazione')  
    plt.title('Accuratezza di addestramento e validazione') 
    plt.xlabel('Epoche')  
    plt.ylabel('Accuratezza')
    plt.legend()  
    plt.grid(True)  
    plt.show()  

    # Plot della perdita
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, loss, 'bo', label='Perdita di addestramento')  
    plt.plot(epochs, val_loss, 'b', label='Perdita di validazione')  
    plt.title('Perdita di addestramento e validazione')  
    plt.xlabel('Epoche') 
    plt.ylabel('Perdita')  
    plt.legend()  
    plt.grid(True)  
    plt.show()  


# Funzione per plottare la matrice di confusione
def plot_confusion_matrix(model, test_data):
    predicted_classes = []  # Lista per memorizzare le previsioni delle classi
    true_classes = []  # Lista per memorizzare le etichette vere

    # Effettua le previsioni su ogni batch
    for images, labels in test_data:
        predictions = model.predict(images, verbose=0)  # Effettua le previsioni senza stampa
        predicted_classes.extend(np.argmax(predictions, axis=1))  # Aggiunge le previsioni alla lista
        true_classes.extend(np.argmax(labels.numpy(), axis=1))  # Aggiunge le etichette vere alla lista

    # Calcola la matrice di confusione
    conf_matrix = confusion_matrix(true_classes, predicted_classes)  # Confronta le etichette vere con le previsioni

    # Visualizzazione della matrice di confusione
    plt.figure(figsize=(8, 5))
    im =plt.imshow(conf_matrix, interpolation='nearest', cmap=plt.cm.Blues)  
    plt.title('Matrice di Confusione')  
    cbar = plt.colorbar(im)  # Aggiungi una barra di colore
    cbar.set_label('Intensità')  # Imposta l'etichetta della barra di colore 

    # Aggiunge le etichette agli assi
    class_names = test_data.class_names  # Ottiene i nomi delle classi
    plt.xticks(np.arange(len(class_names)), class_names, rotation=45)  # Etichette asse x
    plt.yticks(np.arange(len(class_names)), class_names)  # Etichette asse y

    # Etichetta gli assi
    plt.xlabel('Predicted Labels')  
    plt.ylabel('True Labels')  

    # Mostra i valori all'interno delle celle
    threshold = conf_matrix.max() / 2.  # Soglia per il colore del testo
    for i in range(conf_matrix.shape[0]):
        for j in range(conf_matrix.shape[1]):
            plt.text(j, i, format(conf_matrix[i, j], 'd'), 
                     horizontalalignment="center",
                     color="white" if conf_matrix[i, j] > threshold else "black")

    plt.tight_layout()  
    plt.show()  


# Funzione per stampare i risultati del modello sul set di test
def print_model_results(test_data, model):
    class_names = test_data.class_names  # Ottiene i nomi delle classi
    test_loss, test_accuracy, test_precision, test_recall, test_f1_score = model.evaluate(test_data)  # Valuta il modello

    # Calcola la media delle F1 score delle classi
    test_f1_score_macro = np.mean(test_f1_score)

    print(f'Test loss: {test_loss}')  # Stampa la perdita sul test set
    print(f'Test accuracy: {test_accuracy}')  # Stampa l'accuratezza sul test set
    print(f'Test precision: {test_precision}')  # Stampa la precisione sul test set
    print(f'Test recall: {test_recall}')  # Stampa il recall sul test set
    print(f'Test F1 Score per classe: {dict(zip(class_names, test_f1_score))}')  # Stampa il punteggio F1 per classe
    print(f'Test F1 Score macro: {test_f1_score_macro}')  # Stampa la media delle F1 score delle classi


# Funzione per plottare le immagini con CAM
def plot_CAM_image(class_images_cam):
    fig, ax = plt.subplots(nrows=2, ncols=len(class_images_cam), figsize=(15, 7))  

    # Visualizza le immagini normali
    for i, (class_name, (img_path, cam, confidence)) in enumerate(class_images_cam.items()):  # Itera su classi e immagini
        img = tf.keras.utils.load_img(img_path)  # Carica l'immagine
        ax[0][i].imshow(img)  # Mostra l'immagine
        ax[0][i].set_title(class_name)  
        ax[0][i].axis("off")  

    # Visualizza le immagini con CAM
    for i, (class_name, (img_path, cam, confidence)) in enumerate(class_images_cam.items()):
        img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)  # Carica l'immagine (OpenCV legge in BGR, matplotlib vuole RGB)

        ax[1][i].imshow(img)  # Mostra l'immagine originale
        heatmap = np.uint8(cm.jet(cam)[..., :3] * 255)  # Crea la mappa di calore
        im = ax[1][i].imshow(heatmap, cmap='jet', alpha=0.6)  # Sovrappone la mappa di calore
        ax[1][i].set_title(f"{class_name} ({confidence:.2f}%)")  # Imposta il titolo con la confidenza
        ax[1][i].axis("off")

        # Aggiungi una barra di colore per ogni immagine con CAM
        cbar = fig.colorbar(im, ax=ax[1][i], orientation='vertical', pad=0.04)
        cbar.set_label('Heatmap Intensity')

    plt.tight_layout()
    plt.show()

#************************* CAM ***********************#

def create_CAM_XAI_images(classifier_model, directory_path, type_model = "custom_noPrep"):
    # Ottiene i nomi delle classi ordinati nella directory specificata
    class_names = sorted(os.listdir(directory_path))
    # Inizializza un dizionario per memorizzare le immagini CAM per ogni classe
    class_images_cam = {}

    # Controlla il tipo di modello specificato
    if(type_model == "vgg19"):
        # Estrae il modello VGG19 dal modello principale
        model = classifier_model.get_layer("vgg19")
        # Definisce l'ultimo livello convolutivo del vgg19
        last_conv_layer_name = "block5_conv4"
    elif(type_model == "vgg16"):
        # Estrae il modello VGG16 dal modello principale
        model = classifier_model.get_layer("vgg16")
        # Definisce l'ultimo livello convolutivo del vgg16
        last_conv_layer_name = "block5_conv3"
    elif(type_model == "eff_net"):
        # Estrae il modello EfficientNet dal modello principale
        model = classifier_model.get_layer("efficientnetv2-s")
        # Definisce l'ultimo livello convolutivo di efficient net
        last_conv_layer_name = "top_activation"
    else:
        # Usa il modello Custom come è senza modifiche
        model = classifier_model
        if type_model == "cnn_prep":
          # Definisce l'ultimo livello convolutivo del modello custom
          last_conv_layer_name = "add_9"
        else:
          # Definisce l'ultimo livello convolutivo del modello custom
          last_conv_layer_name = "add_4"

    # Crea l'oggetto Gradcam utilizzando il modello specificato
    gradcam = Gradcam(model, clone=True)

    for class_name in class_names:
        # Costruisce il percorso della directory per la classe corrente
        class_dir = os.path.join(directory_path, class_name)
        if os.path.isdir(class_dir):
            # Seleziona un'immagine casuale dalla directory della classe
            img_path = select_random_image(class_dir)

            # Immagine grezza per il modello completo, che applica gia' il proprio preprocessing
            raw_array = get_img_array(img_path, target_size=(IMAGE_WIDTH, IMAGE_HEIGHT))
            # Immagine pre-processata per la sola base convolutiva usata dal Grad-CAM
            img_array = get_img_array(img_path, target_size=(IMAGE_WIDTH, IMAGE_HEIGHT), model = type_model)

            # Fa una predizione con il modello principale
            predizioni = classifier_model.predict(raw_array)
            label = np.argmax(predizioni, axis=1)[0]
            # Calcola la confidenza del modello sull'immagine specifica
            confidence = predizioni[0][label] * 100

            # Crea il CategoricalScore per il GradCAM
            score = CategoricalScore([label])
            
            # Genera la heatmap con GradCAM utilizzando l'ultimo strato convoluzionale specificato
            cam = gradcam(score, img_array, penultimate_layer = last_conv_layer_name)
            # Memorizza il percorso dell'immagine, la CAM generata e la confidenza nel dizionario
            class_images_cam[class_name] = (img_path, cam[0], confidence)

    return class_images_cam


def get_img_array(img_path, target_size, model = "None"):
    # Carica l'immagine
    img = tf.keras.utils.load_img(img_path, target_size=target_size)
    # Converte l'immagine in un array
    img_array  = tf.keras.utils.img_to_array(img)
    # Espande le dimensioni dell'array per adattarsi al modello
    img_array  = np.expand_dims(img_array , axis=0)

    # Esegue il pre-processing dell'immagine in base al tipo di modello
    if model in ("vgg16", "vgg19"):
        img_array = vgg_preprocess_input(img_array)
    elif(model == "eff_net"):
        img_array = efficientnet_preprocess_input(img_array)
    else:
        pass
    # Ritorna l'array dell'immagine pre-processata
    return img_array
