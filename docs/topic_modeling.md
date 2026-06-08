# Pipeline de Topic 

## Description
La classe Topic Modeler implémente un pipeline de modélisation thématique (Topic Modeling) qui repose sur l'algorithme Latent Dirichlet Allocation (LDA). L'objectif est d'identifier automatiquement les thématiques latente dans les textes volumineux sans faire d'annotations préalables.

Le pipeline fonctionne en cinq étapes :
1. Segmentation du texte en sections
2. Prétraitement linguistique (tokenization + suppression des stop word et ponctuation)
3. Construction d'une matrice document-terme
4. Interférence des sujets à l'aide de LDA
5. Extraction des mots-clés représentatifs

## Diagramme du pipeline

```mermaid 
    flowchart TD
    A[Document brut] --> B[Segmentation du texte] 
    B --> C[Section 1] 
    B --> D[Section 2] 
    B --> E[Section N] 
    C --> F[Tokenisation] 
    D --> F 
    E --> F 
    F --> G[Suppression des stopwords] 
    G --> H[Suppression de la ponctuation] 
    H --> I[Documents prétraités] 
    I --> J[CountVectorizer] 
    J --> K[Matrice Document-Terme] 
    K --> L[Latent Dirichlet Allocation LDA] 
    L --> M[Sujet 1] 
    L --> N[Sujet 2] 
    L --> O[Sujet K] 
    M --> P[Top N mots] 
    N --> Q[Top N mots] 
    O --> R[Top N mots] 
    P --> S[Thématiques interprétables] 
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