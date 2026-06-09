# Pipeline de Topic 

## Description
La classe Topic Modeler implémente un pipeline de modélisation thématique (Topic Modeling) qui repose sur l'algorithme Latent Dirichlet Allocation (LDA). L'objectif est d'identifier automatiquement les thématiques latente dans les textes volumineux sans faire d'annotations préalables.

Le pipeline fonctionne en cinq étapes :
1. Nettoyage et segmentation du texte en sections
2. Tokenisation linguistique
3. Filtrage lexical et grammatical
4. Construction de la matrice Document-Terme
5. Inférence des sujets via LDA
6. Extraction des mots-clés représentatifs de chaque sujet

## Diagramme du pipeline

```mermaid 
    flowchart TD

    A[Raw Book] --> B[Text Segmentation]
    
    B --> C[Section 1]
    B --> D[Section 2]
    B --> E[Section N]
    
    C --> F[Tokenization]
    D --> F
    E --> F
    
    F --> G[Stopword Removal]
    G --> H[POS Filtering]
    
    H --> I[Retain Nouns and Adjectives]
    
    I --> J[CountVectorizer]
    J --> K[Document-Term Matrix]
    
    K --> L[Latent Dirichlet Allocation]
    
    L --> M[Topic 1]
    L --> N[Topic 2]
    L --> O[Topic K]
    
    M --> P[Top Words]
    N --> Q[Top Words]
    O --> R[Top Words]
    
    P --> S[Interpretable Themes]
    Q --> S
    R --> S
```

## Bibliothèque utilisée

La bibliothèque [Scikit-Learn](https://scikit-learn.org/stable/?utm_source=chatgpt.com) est utilisée pour l'apprentissage et l'analyse de données en Python.

### CountVectorizer

Le composant **CountVectorizer** permet de transformer un ensemble de documents textuels en une représentation matricielle numérique.

Son rôle consiste à :

1. Construire automatiquement le vocabulaire du corpus.
2. Associer un identifiant unique à chaque terme.
3. Compter les occurrences de chaque mot dans chaque document.
4. Générer la matrice Document-Terme utilisée comme entrée du modèle LDA.


Formule mathématique :

$$
X = \begin{pmatrix} 
x_{11} & \cdots & x_{1m} \\
\vdots & \ddots & \vdots \\
x_{n1} & \cdots & x_{nm}
\end{pmatrix}
$$

Avec :
- **$n$** : le nombre de documents (lignes)
- **$m$** : la taille du vocabulaire (colonnes)
- **$X_{ij}$** : le nombre d'occurrences du mot $j$ dans le document $i$


### LatentDirichletAllocation

La classe **LatentDirichletAllocation** implémente l'algorithme probabiliste LD.


Cette implémentation permet :

- d'apprendre automatiquement les sujets latents
- d'estimer la distribution des sujets dans chaque document
- d'estimer la distribution des mots dans chaque sujet
- d'extraire les mots les plus représentatifs de chaque thématique

```python
lda = LatentDirichletAllocation(
    n_components=n_topics,
    random_state=42
)
```

- **n_components** définit le nombre de sujets à découvrir
- **random_state=42** garantit la reproductibilité des résultats expérimentaux