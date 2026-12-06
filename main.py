import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

# Fixer la graine aléatoire pour garantir des résultats reproductibles
np.random.seed(42)


# ==============================================================================
# FONCTIONS DU RÉSEAU DE NEURONES (MLP)
# ==============================================================================

def Relu(z1):
    return np.maximum(0.0, z1)


def sigmoid(z2):
    return 1 / (1 + np.exp(-z2))


def dRelu(z):
    return (z > 0).astype(float)


def propagation_avant(x, paW1, pab1, paW2, pab2):
    Z1 = np.dot(x, paW1) + pab1
    A1 = Relu(Z1)

    Z2 = np.dot(A1, paW2) + pab2
    A2 = sigmoid(Z2)

    return Z1, A1, Z2, A2


def binary_cross_entropy(y_vrai, y_predit):
    y_predit = np.clip(y_predit, 1e-15, 1 - 1e-15)  # Évite log(0)
    return -np.mean(y_vrai * np.log(y_predit) + (1 - y_vrai) * np.log(1 - y_predit))


def retro_propagation(rpx, rpH, rpZ1, rpW2, y_predit, y_vrai):
    m = rpx.shape[0]
    lambda2 = y_predit - y_vrai
    dW2 = (1 / m) * np.dot(rpH.T, lambda2)
    db2 = np.mean(lambda2, axis=0, keepdims=True)

    # Couche cachée
    lambda1 = np.multiply(np.dot(lambda2, rpW2.T), dRelu(rpZ1))
    dW1 = (1 / m) * np.dot(rpx.T, lambda1)
    db1 = np.mean(lambda1, axis=0, keepdims=True)
    return dW1, db1, dW2, db2


def maj_poids(MW1, MW2, Mb1, Mb2, MdW1, MdW2, Mdb1, Mdb2, Meta):
    MW1 -= Meta * MdW1
    Mb1 -= Meta * Mdb1
    MW2 -= Meta * MdW2
    Mb2 -= Meta * Mdb2
    return MW1, Mb1, MW2, Mb2


def entrainer(X, y, W1, b1, W2, b2, eta, epochs, verbose=True):
    historique_erreur = []
    for i in range(epochs):
        Z1, H, Z2, Y_d = propagation_avant(X, W1, b1, W2, b2)
        erreur = binary_cross_entropy(y, Y_d)
        historique_erreur.append(erreur)
        if verbose and i % 100 == 0:
            print(f"  Époque {i:4d} | Erreur BCE : {erreur:.6f}")
        dW1, db1, dW2, db2 = retro_propagation(X, H, Z1, W2, Y_d, y)
        W1, b1, W2, b2 = maj_poids(W1, W2, b1, b2, dW1, dW2, db1, db2, eta)
    return W1, b1, W2, b2, historique_erreur


# ==============================================================================
# PARTIE 1 : CHARGEMENT ET EXPLORATION DES DONNÉES
# ==============================================================================
print("=" * 65)
print("PARTIE 1 : EXPLORATION DES DONNÉES")
print("=" * 65)

row = pd.read_csv('data_banknote_authentication.csv', header=None, quoting=3)
data = row.replace('"', '', regex=True).astype(float)
data.columns = ['variance', 'skewness', 'curtosis', 'entropy', 'class']

print("Aperçu des 5 premières observations :")
print(data.head())

print(f"\nDimensions du dataset : {data.shape[0]} lignes, {data.shape[1]} colonnes")

print("\nValeurs manquantes par colonne :")
print(data.isnull().sum())

distribution = data.iloc[:, 4].value_counts()
stats = data.iloc[:, 4].value_counts() * 100
print("\nDistribution des classes :")
print(f"  Classe 0 (Vrais billets) : {distribution[0]} ({stats[0]:.2f} %)")
print(f"  Classe 1 (Faux billets)  : {distribution[1]} ({stats[1]:.2f} %)")


# ==============================================================================
# PARTIE 2 : PRÉPARATION ET NORMALISATION DES DONNÉES
# ==============================================================================
y = data["class"].values.reshape(-1, 1)
X = data.drop(["class"], axis=1).values

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler().fit(X_train)
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==============================================================================
# PARTIES 4 À 7 : ENTRAÎNEMENT ET ÉVALUATION DU MODÈLE DE BASE (4 - 8 - 1)
# ==============================================================================
print("\n" + "=" * 65)
print("PARTIES 4 À 7 :")
print("=" * 65)

W1 = np.random.uniform(-1, 1, size=(4, 8))
W2 = np.random.uniform(-1, 1, size=(8, 1))
b1 = np.ones((1, 8))
b2 = np.ones((1, 1))

W1, b1, W2, b2, historique_erreur = entrainer(X_train_scaled, y_train, W1, b1, W2, b2, eta=0.1, epochs=1000, verbose=True)

_, _, _, yd = propagation_avant(X_train_scaled, W1, b1, W2, b2)
erreur_train = binary_cross_entropy(y_train, yd)
print(f"\nErreur finale (BCE) sur l'entraînement : {erreur_train:.6f}")

# Courbe d'apprentissage
plt.plot(historique_erreur)
plt.xlabel("Époques")
plt.ylabel("Erreur Binary Cross-Entropy")
plt.title("Évolution de l'erreur pendant l'apprentissage (4 - 8 - 1)")
plt.grid(True, linestyle="--", alpha=0.5)
plt.savefig("courbe_cout.png", dpi=300)
plt.show()

# Évaluation sur le jeu de test
_, _, _, p = propagation_avant(X_test_scaled, W1, b1, W2, b2)
y_predit = (p >= 0.5).astype(int)

print("\nPerformances sur le jeu de test (4 - 8 - 1) :")
print(f"  Accuracy  : {accuracy_score(y_test, y_predit):.4f}")
print(f"  Précision : {precision_score(y_test, y_predit):.4f}")
print(f"  Rappel    : {recall_score(y_test, y_predit):.4f}")
print(f"  F1-score  : {f1_score(y_test, y_predit):.4f}")
print(f"  Matrice de confusion :\n{confusion_matrix(y_test, y_predit)}")


# ==============================================================================
# PARTIE 8 : EXPÉRIMENTATIONS SUR LES HYPERPARAMÈTRES
# ==============================================================================
print("\n" + "=" * 65)
print("PARTIE 8 : COMPARAISON DES HYPERPARAMÈTRES (1000 époques)")
print("=" * 65)

exp = [(4, 0.01), (8, 0.01), (16, 0.01), (8, 0.1), (16, 0.1)]
resultats = []

for n_h, eta in exp:
    W1_exp = np.random.uniform(-1, 1, size=(4, n_h))
    W2_exp = np.random.uniform(-1, 1, size=(n_h, 1))
    b1_exp = np.ones((1, n_h))
    b2_exp = np.ones((1, 1))

    W1_exp, b1_exp, W2_exp, b2_exp, hist_erreur_exp = entrainer(X_train_scaled, y_train, W1_exp, b1_exp, W2_exp, b2_exp,eta=eta, epochs=1000, verbose=False)

    _, _, _, p_exp = propagation_avant(X_test_scaled, W1_exp, b1_exp, W2_exp, b2_exp)
    y_pred_exp = (p_exp >= 0.5).astype(int)

    resultats.append({
        "Neurones cachés": n_h,
        "Taux d'apprentissage": eta,
        "Erreur finale": round(hist_erreur_exp[-1], 6),
        "Accuracy": round(accuracy_score(y_test, y_pred_exp), 4),
        "F1-score": round(f1_score(y_test, y_pred_exp), 4)
    })

tableau = pd.DataFrame(resultats)
print(tableau.to_string(index=False))


# ==============================================================================
# PARTIE 9 : COMPARAISON AVEC SCIKIT-LEARN (MLPClassifier)
# ==============================================================================
print("\n" + "=" * 65)
print("PARTIE 9 : COMPARAISON MLP MANUEL VS SCIKIT-LEARN ")
print("=" * 65)

# 1. Chronométrage et entraînement du MLP manuel
W1_comp = np.random.uniform(-1, 1, size=(4, 8))
W2_comp = np.random.uniform(-1, 1, size=(8, 1))
b1_comp = np.ones((1, 8))
b2_comp = np.ones((1, 1))

t0 = time.perf_counter()
W1_comp, b1_comp, W2_comp, b2_comp, _ = entrainer(
    X_train_scaled, y_train, W1_comp, b1_comp, W2_comp, b2_comp,
    eta=0.1, epochs=1000, verbose=False
)
temps_manuel = time.perf_counter() - t0

_, _, _, p_manuel = propagation_avant(X_test_scaled, W1_comp, b1_comp, W2_comp, b2_comp)
y_pred_manuel = (p_manuel >= 0.5).astype(int)

# 2. Chronométrage et entraînement de MLPClassifier
model = MLPClassifier(
    hidden_layer_sizes=(8,),
    activation='relu',
    solver='adam',
    max_iter=1000,
    random_state=42
)

t0 = time.perf_counter()
model.fit(X_train_scaled, y_train.ravel())
temps_sklearn = time.perf_counter() - t0

y_pred_sk = model.predict(X_test_scaled)

# 3. Résumé comparatif
print(f"MLP Manuel   -> Temps : {temps_manuel:.4f} s | Accuracy : {accuracy_score(y_test, y_pred_manuel):.4f} | F1-score : {f1_score(y_test, y_pred_manuel):.4f}")
print(f"Scikit-Learn -> Temps : {temps_sklearn:.4f} s | Accuracy : {accuracy_score(y_test, y_pred_sk):.4f} | F1-score : {f1_score(y_test, y_pred_sk):.4f}")
print(f"\nMatrice de confusion Scikit-learn :\n{confusion_matrix(y_test, y_pred_sk)}")









# ==============================================================================
# RÉPONSES AUX QUESTIONS DE RÉDACTION
# ==============================================================================

# ------------------------------------------------------------------------------
# PARTIE 1 : EXPLORATION DES DONNÉES
# ------------------------------------------------------------------------------
# (1) C'est un problème de classification supervisé car on connait les classes finales.
#
# (2) Les variables sont explicatives, car elles permettent de comprendre par rapport
#     à quoi le modèle décide si dans ce cas, on a un faux billet ou un vrai.
#
# (3) La distribution est importante, car elle permet d'organiser les valeurs qu'on a,
#     elle permet aussi d'éviter le faux apprentissage (par exemple si j'ai 95% de vrais
#     billets et 5% de faux, le modèle pourrait dire systématiquement que c'est un vrai
#     billet sans avoir appris à détecter les faux).

# ------------------------------------------------------------------------------
# PARTIE 3 : ARCHITECTURE DU RÉSEAU (MLP)
# ------------------------------------------------------------------------------
# 1) Le réseau possède 4x8 = 32 poids et 8 biais pour la couche 1, et 8x1 = 8 poids
#    avec 1 biais pour la couche 2, ce qui fait 49 paramètres.
#
# 2) On a une matrice W1(4, 8) et W2(8, 1).
#
# 3) Le rôle de chaque couche :
#    - La couche d'entrée : reçoit les variables puis les envoie vers la couche suivante.
#    - La couche cachée : calcule le produit scalaire entre les entrées et les poids,
#      puis applique la fonction d'activation ReLU pour extraire des relations entre les données.
#    - La couche de sortie : prend les résultats calculés et les transforme en réponse
#      finale adaptée au problème.
#
# 4) On utilise la sigmoïde car l'interprétation des valeurs est compressée dans
#    l'intervalle ]0;1[ sous forme d'une probabilité, puis on peut appliquer un seuil
#    pour la répartir dans une classe. La fonction permet de facilement faire le choix
#    de la classe puisqu'on traite un problème de classification binaire.

# ------------------------------------------------------------------------------
# PARTIE 7 : ÉVALUATION DU MODÈLE
# ------------------------------------------------------------------------------
# 1) Le modèle classe les deux catégories correctement avec une accuracy de 98.55%
#    et un F1-score de 0.984.
#
# 2) L'accuracy donne la proportion de vraies prédictions. On pose p cette proportion,
#    donc la proportion de fausses prédictions est 1 - p (ou la somme des coefficients
#    hors de la diagonale, divisée par la somme de tous les éléments de la matrice de confusion).
#
# 3) L'accuracy ne suffit pas car, dans des cas où les classes sont déséquilibrées,
#    la classe majoritaire obtient toujours une forte accuracy.
#
# 4) Vrais Négatifs (VN, haut-gauche) : billets authentiques correctement classés comme authentiques.
# 5) Faux Positifs (FP, haut-droite) : billets authentiques classés à tort comme contrefaits.
# 6) Faux Négatifs (FN, bas-gauche) : billets contrefaits classés à tort comme authentiques.
# 7) Vrais Positifs (VP, bas-droite) : billets contrefaits correctement détectés.

# ------------------------------------------------------------------------------
# PARTIE 8 : EXPÉRIMENTATIONS ET HYPERPARAMÈTRES
# ------------------------------------------------------------------------------
# 1) C'est l'architecture avec 16 neurones cachés et un taux d'apprentissage de 0.1
#    qui donne les meilleurs résultats, car elle obtient la meilleure accuracy (98.55%)
#    et le coût final le plus faible (0.0220).
#
# 2) Le taux d'apprentissage règle la vitesse à laquelle le modèle corrige ses poids.
#    S'il est trop faible (0.01), l'apprentissage est trop lent et n'a pas fini de converger
#    à 1000 époques ; s'il est trop grand, l'erreur risque d'osciller au lieu de descendre.
#
# 3) Quand le nombre de neurones augmente, le réseau a plus de paramètres et peut donc
#    capter des relations plus complexes entre les variables. En revanche, le calcul est
#    plus long et le modèle risque plus facilement de faire du surapprentissage.
#
# 4) On détecte un surapprentissage quand l'erreur sur les données d'entraînement continue
#    de baisser (le modèle apprend par cœur), alors que l'erreur sur les données de test
#    stagne ou remonte.
#
# 5) Pour améliorer la généralisation, on peut arrêter l'entraînement avant que l'erreur
#    de test ne remonte (early stopping), réduire le nombre de neurones cachés, ou ajouter
#    de la régularisation pour limiter la taille des poids.


# 5 : COMPARAISON ENTRE LE MLP MANUEL ET MLPClassifier (SCIKIT-LEARN)
#
# 1. Comparaison des performances  :
# - Des performances quasi identiques et très élevées : les deux implémentations
#   atteignent d'excellents résultats sur le jeu de test (97.82% d'accuracy et 0.9760
#   de F1-score pour le MLP contre 98.18% et 0.9799 pour MLPClassifier), avec
#   0 faux négatif dans les deux cas (100% des faux billets détectés).
# - MLPClassifier est légèrement plus précis et plus stable car :
#   * le MLP manuel utilise une descente de gradient simple avec un taux d'apprentissage fixe (eta = 0.1),
#     tandis que MLPClassifier utilise l'optimiseur Adam, qui ajuste le
#     pas d'apprentissage pour chaque poids et converge vers un minimum plus fin.
#   * MLPClassifier initialise ses poids selon la méthode de Glorot/Xavier et applique par défaut une pénalité de
#     régularisation L2 (alpha=0.0001) qui limite le surapprentissage, alors que le
#     MLP manuel utilise une initialisation uniforme simple dans [-1, 1] sans régularisation.
#   * MLPClassifier stoppe l'apprentissage dès que la fonction de coût cesse de s'améliorer , évitant les
#   oscillations inutiles.
#
# 2. le temps d'exécution :
# - le MLP est nettement plus rapide que le MLP scikitlearn (0.1611 s contre 3.4143 s pour Scikit-learn), car le MLP
#   classique utilise np.dot en mode full-batch.sur une petite matrice, alors que MLPClassifier fait du découpage
#   en mini-batchs + les calculs de l'optimiseur Adam.
# - si le jeu de données contenait des centaines de milliers d'observations, MLPClassifier serait plus rapide et plus
#   économe en mémoire grâce à son entraînement par mini-batchs (batch_size=200 par défaut)
#   et son implémentation optimisée en Cython, alors que le MLP manuel (en full-batch)
#   devrait multiplier l'intégralité des données à chaque époque.