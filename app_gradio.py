import gradio as gr
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image # Nécessaire pour redimensionner l'image du Sketchpad

# --- 1. Chargement du Modèle ---
try:
    # Charge le modèle entraîné (mnist_cnn_model.keras doit exister dans ce répertoire)
    model = load_model('mnist_cnn_model.keras')
    print("Modèle CNN chargé avec succès. Prêt pour la démonstration.")
except Exception as e:
    print(f"Erreur fatale lors du chargement du modèle : {e}")
    print("Veuillez d'abord exécuter 'pretraitement.py' pour créer le fichier 'mnist_cnn_model.keras'.")
    exit()


# --- 2. Fonction de Prédiction pour Gradio ---

def predict_image(img):
    """
    Prépare l'image dessinée par le Sketchpad (numpy array, taille variable) et effectue la prédiction.
    """
    
    # img est un numpy array, nous le convertissons en objet PIL pour le redimensionnement.
    
    # 1. Redimensionnement
    img_pil = Image.fromarray(img).convert('L') # Convertir en niveaux de gris
    
    # Réduction à la taille attendue par le modèle (28x28)
    img_resized = img_pil.resize((28, 28))
    img_array = np.array(img_resized)

    # 2. Reshape et Normalisation
    # Ajout des dimensions pour le batch et le canal : (1, 28, 28, 1)
    img_final = img_array.reshape(1, 28, 28, 1)
    
    # Normalisation (0 à 1)
    img_final = img_final.astype('float32') / 255.0

    # 3. Prédiction
    predictions = model.predict(img_final)[0]

    # 4. Formatage de la sortie (Dictionnaire {classe: probabilité})
    return {str(i): float(predictions[i]) for i in range(10)}


# --- 3. Configuration et Lancement de l'Interface Gradio (Sketchpad) ---

# Utilisation de gr.Sketchpad, le composant correct pour le dessin.
# --- 3. Configuration et Lancement de l'Interface Gradio (Sketchpad) ---

# Entrée : Un canevas de dessin (Sketchpad) pour l'utilisateur
image_input = gr.Sketchpad(
    label="Dessinez un Chiffre (0-9) ici",
    # La taille d'affichage sera gérée par défaut par Gradio
)

# Sortie : Un affichage des probabilités pour les 10 classes
label_output = gr.Label(
    num_top_classes=3,
    label="Probabilités de Classification"
)

# Lancement de l'interface
gr.Interface(
    fn=predict_image,
    inputs=image_input,
    outputs=label_output,
    title="Demonstration Interactive du Modèle CNN MNIST",
    description="Dessinez clairement un chiffre. Le modèle prédira sa valeur et affichera sa confiance.",
    live=True
).launch()