import numpy as np
import matplotlib.pyplot as plt

# --- Le code utilise les variables y_pred_classes, y_true, X_test_cnn, etc., qui doivent être déjà définies ---

# Identifier les erreurs
errors = (y_pred_classes != y_true)

# Créer des sous-ensembles des données en erreur
y_true_errors = y_true[errors]
y_pred_errors = y_pred_classes[errors]
X_test_errors = X_test_cnn[errors]

# Affichage des 25 premières erreurs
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