# Book Summarization Pipeline

## Description

La classe Summarizer implémente un système de résumé automatique extractif pour produire un rapide aperçu d'un livre.

L'objectif n'est pas de résumer l'intégralité du livre mais de générer un résumé de prévisualisation adapté à une bibliothèque numérique.

Le pipeline combine plusieurs techniques de traitement automatique du langage :

1. Latent Semantic Analysis (LSA)
2. TextRank
3. Topic Modeling (LDA)
4. Entity Extraction
5. Détection de bruit narratif
6. Pondération par position dans le livre

Chaque phrase reçoit un score global calculé à partir de ces différents critères. Les phrases les plus représentatives sont ensuite sélectionnées tout en limitant la redondance.


## Diagramme du pipeline

```mermaid
    flowchart TD

    A[Raw Book] --> B[Text Cleaning]
    
    B --> C[Chapter Segmentation]
    
    C --> D[First Chapters Selection]
    
    D --> E[Sentence Extraction]
    
    E --> F[Sentence Filtering]
    
    F --> G[TF-IDF Matrix]
    
    G --> H[LSA Score]
    G --> I[TextRank Score]
    
    A --> J[Topic Modeling]
    A --> K[Entity Extraction]
    
    J --> L[Topic Score]
    K --> M[Entity Score]
    
    H --> N[Final Scoring]
    I --> N
    L --> N
    M --> N
    
    N --> O[Noise Penalties]
    
    O --> P[Position Bonus]
    
    P --> Q[Sentence Ranking]
    
    Q --> R[Redundancy Removal]
    
    R --> S[Final Summary]
```

## Fonctionnement du pipeline

### 1. Préparation du texte

Le texte est d’abord nettoyé :

- normalisation des espaces
- suppression des retours inutiles
- conservation de la structure du livre

```python
text = Summarizer._clean_text(text)
```

Le document est ensuite découpé en chapitres :

```python
chapters = TextProcessor.split_chapters(text)
```

Seuls les **trois premiers chapitres** sont utilisés.

```python
preview_chapters = chapters[:3]
```

Cette approche permet de produire un résumé de présentation.



### 2. Extraction des phrases

Le texte de prévisualisation est segmenté en phrases.

Les phrases sont conservées uniquement si :

- elles contiennent entre 12 et 40 mots
- elles ne sont pas des dialogues
- elles ne contiennent pas de guillemets

```python
nltk.sent_tokenize(text)
```


### 3. Représentation TF-IDF

Les phrases sont converties en vecteurs numériques à l’aide de :

```python
TfidfVectorizer(
    stop_words="english",
    max_df=0.85,
    min_df=2,
    ngram_range=(1, 2)
)
```

Le TF-IDF permet :

- d’identifier les termes importants
- de réduire le poids des mots fréquents
- de préparer les calculs de similarité


### 4. Analyse Sémantique Latente (LSA)

Une réduction de dimension est réalisée via :

```python
TruncatedSVD
```

L’objectif est de récupérer les concepts principaux du texte.

```python
lsa_scores = np.sum(
    np.abs(lsa),
    axis=1
)
```

Les phrases fortement représentées dans l’espace sémantique obtiennent un score plus élevé.

Contribution :

```text
35%
```

---

### 5. TextRank

TextRank construit un graphe de similarité entre les phrases.

La similarité est calculée par :

```python
cosine_similarity(tfidf)
```

Puis un algorithme inspiré de PageRank attribue une importance à chaque phrase.

Formule :

$$
TR(i)=0.15+0.85
\sum_j
Sim(j,i)\times TR(j)
$$

Les phrases les plus connectées au reste du texte obtiennent un score plus important.

Contribution :

```text
30%
```

---

### 6. Topic Modeling

Le résumeur exploite également les sujets détectés par le module `TopicModeler`.

```python
topics = TopicModeler.analyze_topics(...)
```

Les mots-clés extraits par LDA sont comparés aux phrases du résumé.

Plus une phrase contient de mots associés aux sujets principaux du livre, plus son score augmente.

Contribution :

```text
15%
```

---

### 7. Extraction d’Entités

Le module d’extraction d’entités identifie :

- les personnages
- les lieux

```python
entities = EntityExtractor.extract_entities(...)
```

Les entités les plus fréquentes sont utilisées comme indicateurs narratifs.

Exemple (ALice in Wonderland) :

```text
Alice
Rabbit
Queen
Wonderland
Garden
```

Une phrase mentionnant plusieurs entités importantes reçoit un bonus.

Contribution :

```text
35%
```

---

### 8. Pénalités

Certaines phrases sont volontairement pénalisées comme : 

- Les dialogues 
- Les phrases trop courtes
- Les question répétitives


### 9. Suppression des titres et chapitres

Des protections supplémentaires empêchent la sélection de :

- Titres de chapitres
- Titres isolés
- Lignes majoritairement en majuscules
- Fragments non terminés
- Les phrases sans ponctuation finale


### 10. Bonus de position

Le summarizer est conçu pour produire un aperçu de catalogue. Les phrases situées au début du livre reçoivent donc un bonus important.

```python
if pos < 0.10:
    +0.80
elif pos < 0.25:
    +0.50
elif pos < 0.50:
    +0.20
```

Cette stratégie permet de privilégier :

- l’introduction du contexte
- les personnages principaux
- l’élément déclencheur de l’histoire



### 11. Sélection finale

Les phrases sont triées selon leur score global :

```python
ranked = np.argsort(
    final_scores
)[::-1]
```


### 12. Anti-redondance

Avant d’ajouter une phrase au résumé, une vérification de similarité est effectuée :

```python
cosine_similarity(
    sentence,
    kept_sentence
)
```

Si :

$$
similarité > 0.80
$$

la phrase est ignorée. Cette étape évite les répétitions.



### 13. Reconstruction du résumé

Les phrases retenues sont réordonnées selon leur position originale :

```python
selected = sorted(
    selected,
    key=lambda s: sentences.index(s)
)
```

Cela permet une lecture naturelle et cohérente.
