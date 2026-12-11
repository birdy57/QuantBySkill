# Prototype .nprof

Version expérimentale 1. Un profil est un fichier UTF-8 JSON Lines. La première ligne est un enregistrement `header`, suivi d’un enregistrement `tensor` par tenseur et d’un enregistrement final `complete`. Vérifier le code de sortie de `quantbyskill profile` et la présence du marqueur final. Le compteur du marqueur doit être identique au nombre de lignes `tensor` et à `header.tensor_count`.

| Champ | Sens |
| --- | --- |
| `schema`, `scope` | `1` et `static` |
| `sha256`, `file_bytes` | Identité et taille du fichier GGUF entier, même si un seul tenseur est profilé |
| `architecture`, `gguf_version` | Architecture déclarée, éventuellement absente, et version GGUF |
| `tensor_count`, `file_tensor_count` | Nombre de tenseurs dans le profil et dans le fichier respectivement |
| `name`, `type`, `shape` | Identité du tenseur dans ce GGUF, type GGML et dimensions dans l’ordre GGML. La forme est normalisée selon la convention GGML et omet les dimensions unitaires finales. |
| `offset`, `bytes`, `elements` | Position absolue dans le fichier, longueur du payload et nombre d’éléments |
| `byte_entropy_bits` | Entropie marginale en bits par octet encodé. Les en-têtes et l’alignement ne sont pas inclus. |
| `stored_exponents` | Histogramme des exposants biaisés F16, BF16 ou F32, y compris les exposants spéciaux. Tableau vide pour les autres types. |
| `weights` | Statistiques des valeurs décodées, ou `null` pour un type sans décodeur flottant exposé. |

La moyenne et la variance de population utilisent Welford en double précision sur les valeurs finies. L’écart type est la racine de la variance. Les zéros incluent les deux signes. Le compteur `near_zero` inclut les zéros et correspond à `abs(w) ≤ 1e-6`. Le compteur `outliers` utilise `abs(w−mean) > 6 × stddev` et une seconde passe quand la variance est positive. Les seuils figurent dans l’en-tête. NaN et infinis signés sont comptés séparément. Sans valeur finie, les moments et les extrema sont `null`.

Le périmètre est un fichier ou un shard. Le prototype est séquentiel. Un futur index associera l’identité de modèle, le tenseur et des plages de blocs fixes à des positions dans un profil. Tester le coût de lecture partielle, l’ajout de statistiques, la fusion de partitions et la taille sur plusieurs millions de blocs avant de retenir un format binaire.

Le manifeste JSON de `quantbyskill candidates` lie les scores locaux à une iMatrix dense et aux poids d’origine par SHA-256. Le profil de [sondage en inférence](../benchmarks/probe_tensor_sensitivity.py) porte en plus l’identité du GGUF perturbé de référence, du corpus, le type source, le type essayé et les métriques par changement. Ces sorties expérimentales ont leur propre schéma versionné. Elles fournissent des données pour la prochaine extension de `.nprof`.

L’expérience sur le Gram d’activations conserve un compte et un triangle F64 par tenseur dans un profil compagnon, avec les SHA‑256 du modèle, des archives et des textes dans un manifeste. Pour étendre la collecte, mesurer le coût de profils par blocs et la stabilité entre corpus avant de choisir leur indexation. [Contexte scientifique](SCIENCE.fr.md)
