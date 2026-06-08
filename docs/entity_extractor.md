# Pipeline d'Extraction d'Entités Nommées

## Description

La classe `EntityExtractor` implémente un pipeline de reconnaissance d'entités nommées (*Named Entity Recognition - NER*). Son objectif est d'identifier automatiquement les personnages et les lieux présents dans un texte.

Le pipeline fonctionne en six étapes :

1. Segmentation du texte en sections
2. Détection des entités avec le modèle NER de Flair
3. Normalisation des entités détectées
4. Filtrage des entités parasites
5. Classification des entités (Personnes et Lieux)
6. Conservation des entités les plus fréquentes

## Diagramme du pipeline

```mermaid
flowchart TD

    A[Document brut] --> B[Segmentation du texte]

    B --> C[Sections]

    C --> D[Flair NER]

    D --> E[Entités détectées]

    E --> F[Normalisation]

    F --> G[Filtrage du bruit]

    G --> H[Mémoire des entités]

    H --> I[Classification]

    I --> J[Personnages PER]
    I --> K[Lieux LOC]

    J --> L[Comptage des occurrences]
    K --> L

    L --> M[Filtrage des entités rares]

    M --> N[Liste finale des personnages]
    M --> O[Liste finale des lieux]
```

## Bibliothèques utilisées

### Flair

La bibliothèque Flair est utilisée pour la reconnaissance d'entités nommées.


Le modèle :

```python
SequenceTagger.load("flair/ner-english-fast")
```

permet de détecter automatiquement :

* les personnes (`PER`)
* les lieux (`LOC`)

à partir du texte.


### defaultdict

```python
from collections import defaultdict
```

Cette structure permet de compter efficacement le nombre d'occurrences de chaque personnage et lieu dans le texte.


