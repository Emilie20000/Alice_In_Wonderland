# Alice in Wonderland

Alice in Wonderland est une application Python de traitement automatique de textes basée sur le catalogue Project Gutenberg.

Le projet permet de :

* télécharger automatiquement des livres Gutenberg ;
* nettoyer et prétraiter les textes ;
* effectuer de la tokenisation, normalisation et POS tagging ;
* calculer des métriques de diversité lexicale ;
* extraire les personnages et lieux principaux ;
* identifier les thèmes dominants d’un livre via LDA ;
* générer des résumés automatiques ;
* rechercher des livres similaires ;
* produire une fiche complète d’un livre.



# Installation

## Cloner le dépôt

```bash
git clone git@github.com:EpitechMscProPromo2028/T-AIA-600-LIL_10.git
```


# Exécution avec Docker

## Construction de l'image et lancement du conteneur

```bash
ocker compose up --build -d
```

## Se connecter au conteneur

```bash
docker exec -it bookworm bash
```


# Structure du projet

```text
├── books

├── cache
│  ├── cache_manager.py
│  ├── __init__.py

├── data
│ └── pg_catalog.csv
├── docker-compose.yml
├── Dockerfile
├── docs
│   ├── entity_extractor.md
│   ├── similarity_search.md
│   ├── summarization.md
│   └── topic_modeling.md
├── legacy
│  ├── calculator.py
│  └── tools.py
├── main.py
├── README.md
├── requirements.txt
└── src
    ├── catalog.py
    ├── downloader.py
    ├── entity_extractor.py
    ├── entity_memory.py
    ├── exceptions.py
    ├── lexical_diversity.py
    ├── models
         ├── book_card.py
         ├── book.py
         ├── __init__.py
    ├── preprocessing.py
  
    ├── similarity_search.py
    ├── summarizer.py
    └── topic_modeler.py
```

---

# Commandes disponibles

## Informations d'un livre

Affiche les métadonnées présentes dans le catalogue.

```bash
./main.py --info 11
```

Exemple :

```text
ID: 11
Title: Alice's Adventures in Wonderland
Author: Lewis Carroll
```


## Télécharger un livre

```bash
./main.py --download 11
```

Exemple :

```text
Book downloaded: books/11.txt
```

# Prétraitement

## Nettoyage

Nettoie un texte Gutenberg :

```bash
./main.py --clean books/11.txt
```

Version en minuscules :

```bash
./main.py --clean books/11.txt --lower
```

---

## Tokenisation

Découpage en mots :

```bash
./main.py --tokenize "Alice was beginning to get tired."
```

Découpage en phrases :

```bash
./main.py --tokenize books/11.txt --sent
```

Suppression des stopwords :

```bash
./main.py --tokenize books/11.txt --stop
```

Suppression de la ponctuation :

```bash
./main.py --tokenize books/11.txt --punct
```

Stemming :

```bash
./main.py --tokenize books/11.txt --stem
```


## POS Tagging

```bash
./main.py --postag "The Caterpillar was the first to speak. What size do you want to be? it
asked."
```

Exemple :

```text
[('Alice', 'NNP'),
 ('follows', 'VBZ'),
 ('the', 'DT'),
 ('rabbit', 'NN')]
```



## Normalisation

Lemmatisation :

```bash
./main.py --normalize "The game is going on rather better now"
```

Stemming :

```bash
./main.py --normalize "The game is going on rather better now" --stem
```

---

## Analyse lexicale

Calcule plusieurs indicateurs de richesse lexicale.

```bash
./main.py --lexdiv 11
```

Mesures calculées :

| Clé | Description |
|------|-------------|
| `tok` | Nombre total de tokens (mots) dans le texte |
| `typ` | Nombre de types distincts (vocabulaire unique) |
| `hap` | Nombre d'hapax legomena (mots apparaissant une seule fois) |
| `ttr` | Type-Token Ratio : diversité lexicale (`typ / tok`) |
| `mwl` | Mean Word Length : longueur moyenne des mots |
| `mwf` | Mean Word Frequency : fréquence moyenne des mots du corpus |



## Topic Modeling

[Détection automatique des thèmes dominants via LDA.](./docs/topic_modeling.md)


# Extraction d'entités

[Extraction des personnages et lieux principaux.](./docs/entity_extractor.md)


## Résumé automatique

[Génère un résumé extractif court.](./docs/summarization.md)


## Recherche de similarité

[Recherche les livres les plus proches.](./docs/similarity_search.md)


## Fiche complète d'un livre

Produit une carte contenant toutes les analyses.

```bash
./main.py --card 11
```

Exemple :

```python
{
"info": {"id": str, "authors": str, "bookshelves": str},
"lexdiv": {"tok": int, "typ": int, "hap": int,
"ttr": float, "mwl": float, "mwf": float},
"topics": {1: list[str], ..., 4: list[str]},
"entities": {"characters": list[str], "locations": list[str]},
"summary": str,
"similar": ["title1", ..., "title5"],
}
```


## Système de cache

Les résultats sont automatiquement mis en cache :

* topics
* entities
* summaries
* lexical diversity

Cela évite de recalculer les analyses déjà effectuées.


## Système de mémoire

Les entités détectées sont mémorisées entre les exécutions :

* personnages (PER)
* lieux (LOC)

Le système conserve l'historique des classifications dans un fichier local et réutilise le label le plus fréquent lorsqu'une entité a déjà été observée plusieurs fois.

Cela améliore progressivement la cohérence de l'extraction d'entités et réduit certaines erreurs du modèle NER.


## Technologies utilisées

* Python 3
* NLTK
* NumPy
* Scikit-Learn
* Docker
* Flair


