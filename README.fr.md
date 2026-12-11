# QuantBySkill by Connectiva

[English](README.md) · [Catalogue des bancs](docs/BENCHMARKS.fr.md) · [Documentation scientifique](docs/SCIENCE.fr.md) · [Guide de reproduction](docs/REPRODUCTION.fr.md)

**Compression GGUF adaptative avec préservation sélective des compétences.** QuantBySkill recherche un modèle quantifié sous un plafond d’octets. Fournis des exemples d’un domaine pour privilégier des capacités déjà acquises par le modèle, comme les connaissances médicales, la lecture technique ou l’utilisation d’outils. Le compresseur ajuste la quantification et la répartition des bits, sans fine-tuning des poids d’origine.

Développé par **Stéphane Guth**.

## Tests et résultats

**Validation de la version sur CPU.** Les 2 tests CTest et les 23 tests Python passent. Sur SmolLM2-135M, les trois modes ont produit un GGUF valide sous le plafond de **106 Mo** et ont retenu la référence calibrée de llama.cpp. Le solveur avancé a aussi exporté un GGUF à exactement **105 453 856 octets**. Le compresseur a rejeté un plafond impossible d’un octet. [Reproduire les tests CPU](docs/REPRODUCTION.fr.md#lancer-et-lire-la-comparaison)

### Bancs de recherche

| Évaluation | Résultat face à la référence | Conditions et limites |
| --- | --- | --- |
| **Utilisation d’outils sur Qwen3-14B** | **191/192 tâches MCP contre 180/192**, soit **+5,73 points** (IC à 95 % **[2,60 à 9,38]**) | Même taille GGUF et même VRAM. Les tests ultérieurs n’ont pas établi la généralisation à des familles d’outils inconnues. |
| **Connaissances médicales sur Qwen3-14B** | **60,65 % contre 51,25 %** sur 799 questions bilingues, soit **+9,40 points** (IC à 95 % **[6,90 à 11,93]**) | Même taille GGUF et même VRAM. Les critères de compétences générales restaient ouverts. |
| **Olala Mini 7A1B sur des tickets techniques en français** | Le Q4 mixte obtient **45/64**, comme le BF16 d’origine, contre **40/64** pour le Q8_0 officiel sur ce banc. | **32,3 % de stockage et 22,9 % de VRAM en moins** face au Q8_0. La génération est plus lente. [Méthode et incertitude](docs/SCIENCE.fr.md#olala-q4-en-hébergement-et-voip) |
| **Utilisation d’outils avec Qwen3-14B G20 ciblé** | **198/240 contre 146/240** réussites strictes face à G20 natif | Même taille GGUF. Le ciblé consomme 158 Mio de VRAM de plus et échoue au garde-fou d’autorisation avec 17 trajectoires comportant une proposition interdite. |
| **Qwen3-1.7B Q8_0 universel** | **−17,2 % de KL sur C4 anglais** et **−16,7 % sur Wikipédia français** | Même taille GGUF et même effort de calibration que la référence locale. La non-infériorité de perplexité reste indémontrée. |
| **Audit MCP face à xLAM-2-3B fine-tuné** | **64/64 contre 15/64** réussites strictes pour Qwen3-14B F-agent | 6 082 contre 6 502 Mio de VRAM sur RTX 4090. xLAM reste plus rapide en prefill. |
| **Qwen3-1.7B IQ4_XS T** | **5,52 % de stockage** et **50 Mio de VRAM** économisés face à IQ4_NL | OpenBookQA, BoolQ et GSM8K ont été mesurés. Le prefill et certaines tâches bloquent la qualification. |

Les résultats sur tâches ci-dessus utilisent des recettes de recherche. Les modes métier publics utilisent la calibration guidée par corpus et la précision mixte, avec un corpus distinct pour la confirmation. [Protocoles, résultats et limites](docs/SCIENCE.fr.md)

**Au-delà de ce tableau.** Le catalogue recense **45 rapports de mesures historiques**, dont des comparaisons CPU et CUDA, des mesures de prefill et de génération, des ablations de calibration et des essais qui n’ont pas franchi les critères de qualification. [Consulter les bancs](docs/BENCHMARKS.fr.md)

## Fonctionnement de la compression

La commande valide les fichiers GGUF candidats et compare leurs logits à ceux du modèle de pleine précision. Elle les mesure face à des candidats calibrés par llama.cpp et conserve la référence calibrée quand une autre recette échoue aux critères de confirmation.

| Mode | Politique de sélection |
| --- | --- |
| `universal` (défaut) | Calibre sur un corpus général et privilégie la fidélité générale. |
| `specialized` | Calibre sur un corpus métier et classe les recettes selon leur fidélité sur le domaine, avec des contrôles généraux et métier sur les textes réservés. |
| `hybrid` | Mélange les statistiques de calibration générale et métier et pondère les deux objectifs de fidélité. |

## Compiler sur Linux x86-64

Il faut un compilateur C++20, CMake 3.24 ou supérieur, Ninja, Git, les en-têtes de développement OpenSSL 3 et [uv](https://docs.astral.sh/uv/) pour l’environnement Python 3.12. Les commandes ci-dessous utilisent le CPU. CMake récupère la révision épinglée de GGML et le second script compile les outils llama.cpp à leur révision de référence.

```bash
cmake -S . -B build/native -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --parallel 4
scripts/build-tools.sh

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
ctest --test-dir build/native --output-on-failure
.venv/bin/python -m unittest discover -s benchmarks
```

Si tu disposes déjà d’un build llama.cpp compatible, indique le répertoire de ses outils avec `--bin`. Le [guide de reproduction](docs/REPRODUCTION.fr.md) fournit un exemple complet avec le modèle public SmolLM2-135M et WikiText-2, aux révisions épinglées.

## Compresser un GGUF sous un plafond

Pars d’un GGUF F32, F16 ou BF16 en un seul fichier, avec trois corpus distincts encodés en UTF-8. La sélection choisit un candidat et le corpus réservé vérifie ce choix. Avec un corpus indépendant supplémentaire, `--final-holdout` permet un audit final.

```bash
.venv/bin/python benchmarks/compress_llm.py model-bf16.gguf results/universal \
  --calibration data/general/calibration.txt \
  --selection data/general/selection.txt \
  --holdout data/general/holdout.txt \
  --max-bytes 5000000000 --bin build/llama-cpu/bin
```

Pour privilégier l’assistance technique, ajoute les options ci-dessous en choisissant un nouveau répertoire de sortie. Le répertoire métier doit fournir ses propres `calibration.txt`, `selection.txt` et `holdout.txt`.

```bash
--mode specialized --domain assistance-technique --domain-corpus-dir data/support
```

Pour équilibrer fidélité générale et métier, utilise `--mode hybrid` avec les mêmes fichiers et, au besoin, `--domain-weight 0.6` pour ajuster le poids du classement. Évalue ensuite le modèle sur les tâches visées. Le nom du domaine sert d’étiquette et les données fournies orientent la sélection.

Le répertoire de sortie contient `model.gguf`, `report.json`, les mesures des candidats et les journaux. Un budget de 5 000 000 000 octets fixe un **plafond de 5 Go sur le fichier**. La VRAM du service comprend aussi le cache KV et les tampons d’inférence. Avec une calibration et un GGUF de référence déjà obtenus, `benchmarks/select_precision.py` accepte `--budget-bytes N --exact-budget`. Les codecs et l’alignement des tenseurs déterminent les tailles réalisables. [Taille exacte et validation](docs/REPRODUCTION.fr.md#taille-exacte)

Le code et la documentation QuantBySkill sont sous [GPL-3.0-only](LICENSE). Voir les [notices tierces et la provenance des données](THIRD_PARTY.md) ainsi que le [registre des références](research/bibliography/references.json).
