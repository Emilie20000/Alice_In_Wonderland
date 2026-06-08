# Pipeline de recherche de livres similaires

## Description

La classe `SimilaritySearch` permet de retrouver automatiquement les livres les plus proches d'un ouvrage donné à partir de leur titre, auteur et catégories.

Le pipeline fonctionne en cinq étapes :

1. Chargement du catalogue de livres
2. Prétraitement des métadonnées
3. Vectorisation TF-IDF
4. Calcul de similarité cosinus
5. Sélection des livres les plus proches

## Diagramme du pipeline

```mermaid
flowchart TD

    A[Catalogue Gutenberg]

    A --> B[Titre + Auteur + Catégories]

    B --> C[Nettoyage du texte]

    C --> D[TF-IDF Vectorizer]

    D --> E[Matrice TF-IDF]

    E --> F[Livre cible]

    F --> G[Similarité cosinus]

    G --> H[Classement des scores]

    H --> I[Top N livres similaires]
```

## Bibliothèques utilisées

### TfidfVectorizer

Le composant TF-IDF transforme les descriptions textuelles des livres en vecteurs numériques.

Il attribue un poids élevé aux termes caractéristiques d'un livre et réduit l'importance des termes très fréquents.

### Cosine Similarity

La similarité cosinus mesure la proximité entre deux vecteurs TF-IDF.

Formule :

$$
\text{Similarité}(A, B) = \frac{A \cdot B}{||A|| \times ||B||} = \cos(\theta)
$$

Interprétation du score :
- **Proche de 1** : Forte similarité (les vecteurs pointent dans la même direction, $\theta \approx 0^\circ$).
- **Proche de 0** : Peu ou pas de similarité (les vecteurs sont orthogonaux, $\theta \approx 90^\circ$).
- **Proche de -1** : Dissimilarité forte (les vecteurs pointent dans des directions opposées, $\theta \approx 180^\circ$).   


### Joblib

```python
import joblib
```

Joblib est utilisé pour sauvegarder et recharger la matrice TF-IDF déjà calculée.

Cela évite de reconstruire le modèle à chaque exécution et améliore les performances.
