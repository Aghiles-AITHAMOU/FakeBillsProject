import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sklearn as skl
from pandas import DataFrame
from pandas.io.parsers import TextFileReader

#Parie 1:

#Charger les données
raw = pd.read_csv('data_banknote_authentication.csv',header = None,quoting=3)
#(pour celyane) quoting touche aux guillemets = 3 pour dire que c'est du text normal pas un truc special ex(un string a besoin de "exmeple")
data = raw.replace('"' ,"", regex = True).astype(float)#regex fait une recherche approfondie des guillemets mm si elles sont collés à un int il l'a trouve
data.columns = ['variance','skewness','curtosis','entropy','class']

#afficehr les 5 premieres observations
first_f =data.iloc[0:5, 0:5] # v.iloc[rows , cols]  0:5 de 0->4
#print(first_f)

#le nombre d'observations et de variables
print(data)
# 1372 Observations( les lignes )  et 5 variables (les colonnes)

#vérfifer s'il ya des valeurs manquantes
MisssingVals = data.isnull().sum() # --> (pour celyane) isnull donne le mm tableau avec true si la case est nulle sinn false et faire la somme de true c'est a dire de (1) c'ets comme compter le nombre de nuls
print(MisssingVals)

#Etudier la distribution des deux classes
print(data.iloc[: , 4].value_counts()) #on a 762 "0" et  610 "1"
#(pour celyane) data.iloc c'est comme faire liste[] mais là on a lignes et colonnes
#on peut ecrire [1:3 , 4:6] et quand on a ' : ' c'est de 0 à la fin pour les lignes

#calculer les statistiques descriptives
stats = data.iloc[: , 4].value_counts(1)*100
print(stats)


#QUESTIOS________________________
#(1)C'est un problème de classification supérvisé car on connait les classes finales.
#(2)Les variables sont explicatives, car elles permettent de comprendre par rapport à quoi le modèle décide
#si dans ce cas, on a un faux billet ou un vrai.
#(3)La distribution est importante, car elle permet d'organiser les valeurs qu'on a,
#elle permet aussi d'eviter le faux apprentissage (par exemple si j'ai 95% de vrais billets et 5% de faux,le
#modèle pourrait dire systématiquement que c'est un vrai billet sans avoir appris à detecter les faux).
#________________________________


