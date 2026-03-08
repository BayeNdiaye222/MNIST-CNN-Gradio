import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, MaxPooling2D, Flatten, Dropout
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# --- 1. Chargement et Préparation des Données ---

# Chargement du jeu de données complet
(X_train_full, y_train_full), (X_test, y_test) = mnist.load_data()

# Normalisation : Mise à l'échelle des pixels de [0, 255] à [0, 1]
X_train_full = X_train_full.astype('float32') / 255
X_test = X_test.astype('float32') / 255

# Séparation de l'ensemble d'entraînement en Entraînement (50k) et Validation (10k)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, 
    y_train_full, 
    test_size=1/6, 
    random_state=42 
)

# Reshape pour CNN : Ajout de la dimension du canal (1 pour niveau de gris)
X_train_cnn = X_train.reshape(X_train.shape[0], 28, 28, 1)
X_val_cnn = X_val.reshape(X_val.shape[0], 28, 28, 1)
X_test_cnn = X_test.reshape(X_test.shape[0], 28, 28, 1)

# One-Hot Encoding des étiquettes (y)
y_train_cat = to_categorical(y_train, num_classes=10)
y_val_cat = to_categorical(y_val, num_classes=10)
y_test_cat = to_categorical(y_test, num_classes=10)

print("--- Préparation des Données ---")
print(f"Forme des données d'entraînement (CNN) : {X_train_cnn.shape}")
print("-" * 35)


# --- 2. Construction du Modèle CNN Optimisé ---

model_cnn_opti = Sequential([
    # Couche 1 : Convolution + Pooling
    Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    MaxPooling2D((2, 2)),
    
    # Couche 2 : Convolution + Pooling
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    
    # Régularisation
    Dropout(0.25),
    
    Flatten(),
    
    # Couches Denses
    Dense(128, activation='relu'), 
    Dropout(0.5),
    
    # Couche de sortie
    Dense(10, activation='softmax')
])

# Compilation
model_cnn_opti.compile(
    optimizer='adam',
    loss='categorical_crossentropy', 
    metrics=['accuracy']
)

model_cnn_opti.summary()


# --- 3. Entraînement du Modèle ---

print("\n--- Entraînement du Modèle CNN Optimisé ---")
history_cnn_opti = model_cnn_opti.fit(
    X_train_cnn, 
    y_train_cat, 
    epochs=15, 
    batch_size=128, 
    verbose=1,
    validation_data=(X_val_cnn, y_val_cat) 
)


# --- 4. Évaluation Finale ---

loss_cnn_test, accuracy_cnn_test = model_cnn_opti.evaluate(X_test_cnn, y_test_cat, verbose=0)
print("\n--- Résultats Finaux sur l'ensemble de TEST ---")
print(f"Précision du modèle CNN optimisé : {accuracy_cnn_test*100:.4f}%")
model_cnn_opti.save('mnist_cnn_model.keras')


# --------------------------------------------------------------------------------
# 📊 --- 5. ANALYSE ET VISUALISATION FINALE --- 📊
# --------------------------------------------------------------------------------

# --- 5.1 Visualisation des Courbes d'Apprentissage ---
print("\n--- Visualisation des Courbes d'Apprentissage ---")

# Création de la figure avec deux sous-graphiques
plt.figure(figsize=(12, 5))

# Sous-graphique 1 : Courbe de Perte (Loss)
plt.subplot(1, 2, 1)
plt.plot(history_cnn_opti.history['loss'], label='Perte (Entraînement)')
plt.plot(history_cnn_opti.history['val_loss'], label='Perte (Validation)')
plt.title('Courbe de Perte (Loss)')
plt.xlabel('Époque')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

# Sous-graphique 2 : Courbe de Précision (Accuracy)
plt.subplot(1, 2, 2)
plt.plot(history_cnn_opti.history['accuracy'], label='Précision (Entraînement)')
plt.plot(history_cnn_opti.history['val_accuracy'], label='Précision (Validation)')
plt.title('Courbe de Précision (Accuracy)')
plt.xlabel('Époque')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()


# --- 5.2 Matrice de Confusion ---
print("\n--- Analyse des Erreurs : Matrice de Confusion ---")

y_pred_probs = model_cnn_opti.predict(X_test_cnn)
y_pred_classes = np.argmax(y_pred_probs, axis=1)
y_true = y_test 
cm = confusion_matrix(y_true, y_pred_classes)

plt.figure(figsize=(10, 8))
sns.heatmap(
    cm, 
    annot=True, 
    fmt='d', 
    cmap='Blues',
    cbar=False
)
plt.title(f'Matrice de Confusion (Précision : {accuracy_cnn_test*100:.2f}%)')
plt.xlabel('Prédiction du Modèle')
plt.ylabel('Vraie Classe')
plt.show()


# --- 5.3 Affichage des Erreurs ---
print("\n--- Affichage des Erreurs ---")

errors = (y_pred_classes != y_true)
y_true_errors = y_true[errors]
y_pred_errors = y_pred_classes[errors]
X_test_errors = X_test_cnn[errors]

n_errors_to_show = 25
X_test_errors = X_test_errors[:n_errors_to_show]
y_true_errors = y_true_errors[:n_errors_to_show]
y_pred_errors = y_pred_errors[:n_errors_to_show]

fig, axes = plt.subplots(5, 5, figsize=(12, 12))
fig.suptitle(f"Erreurs de Classification (Total affiché : {len(y_true_errors)})", fontsize=16)

for i, ax in enumerate(axes.flat):
    if i < len(X_test_errors):
        ax.imshow(X_test_errors[i].reshape(28, 28), cmap='gray')
        ax.set_title(f"Vrai: {y_true_errors[i]}\nPrédit: {y_pred_errors[i]}", color='red')
        ax.set_xticks([])
        ax.set_yticks([])
    else:
        ax.axis('off')

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()

# Fin du projet MNIST