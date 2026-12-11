# TensoTrim

[English](README.md) · [Documentation scientifique](docs/SCIENCE.fr.md) · [Guide de reproduction](docs/REPRODUCTION.fr.md)

**Compression GGUF adaptative avec préservation sélective des compétences.** TensoTrim recherche un modèle quantifié sous un plafond d’octets. Fournis des exemples d’un domaine pour privilégier des capacités déjà acquises par le modèle, comme les connaissances médicales, la lecture technique ou l’utilisation d’outils. Le compresseur ajuste la quantification et la répartition des bits, sans fine-tuning des poids d’origine.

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

## Résultats de recherche

- **Utilisation d’outils.** Un Qwen3-14B orienté outils réussit **191/192 tâches MCP**, contre **180/192** pour sa référence généraliste calibrée, à taille et VRAM identiques.
- **Connaissances médicales.** Sur 799 questions bilingues, Qwen3-14B gagne **9,40 points** à taille et VRAM identiques avec calibration médicale et allocation différentielle.

Ces résultats proviennent de recettes de recherche évaluées sur des panneaux précis. Les modes métier publics utilisent la calibration guidée par corpus et la précision mixte. La documentation scientifique détaille les allocations fondées sur les tâches, les confirmations suivantes, les échecs de transfert et les cas où l’économie de VRAM s’accompagne d’une baisse des opérations réussies. [Méthodes, résultats et limites](docs/SCIENCE.fr.md)

Le code et la documentation TensoTrim sont sous [GPL-3.0-only](LICENSE). Voir les [notices tierces et la provenance des données](THIRD_PARTY.md) ainsi que le [registre des références](research/bibliography/references.json).
