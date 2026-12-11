# Reproduire la comparaison CPU

[English version](REPRODUCTION.md) · [Documentation scientifique](SCIENCE.fr.md)

Cet exemple compare le GGUF retenu par QuantBySkill à sa référence native llama.cpp calibrée, sur les mêmes textes réservés. Il vérifie les trois modes sur un petit modèle sous un plafond de **106 000 000 octets**. Le domaine d’exemple est une partie distincte de WikiText-2 qui sert à vérifier l’interface. Une étude sur une compétence métier exige un corpus représentatif et des tâches fonctionnelles indépendantes.

## Compiler et récupérer les entrées

Depuis la racine du dépôt sur Linux x86-64, installer Git, CMake 3.24 ou supérieur, Ninja, un compilateur C++20, les en-têtes OpenSSL 3, curl et [uv](https://docs.astral.sh/uv/). Prévoir un accès aux dépôts amont épinglés et plusieurs Gio de disque. Les binaires, données et résultats sont écrits dans des dossiers ignorés par Git.

```bash
cmake -S . -B build/native -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --parallel 4
scripts/build-tools.sh

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-demo.txt
uv venv --python 3.12 .venv-llama-convert
uv pip install --python .venv-llama-convert/bin/python \
  -r build/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt

scripts/prepare-smollm2.sh
```

L’exemple vérifie le SHA-256 des [fichiers amont](../scripts/smollm2-inputs.sha256) et du GGUF BF16 converti. Il génère six partitions et enregistre leurs plages de lignes et leurs empreintes. Les corpus général et métier utilisent des lignes distinctes pour la calibration, la sélection et la réserve. Le script retire également les lignes répétées d’au moins douze mots entre ces six partitions.

| Entrée | Révision ou empreinte |
| --- | --- |
| GGML compilé avec QuantBySkill | `25eec6f32713886390debe9b03785aa82f015ce3` |
| Outils CPU llama.cpp et convertisseur HF | `4066b9d406ec1dd4f82809cd735f515adca607ce` |
| [Source de SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) | `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` |
| [WikiText-2 brut](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) | `b08601e04326c79dfdd32d625aee71d232d685c3` |
| SHA-256 du GGUF BF16 converti | `95a3ac4dda6eb8e0fa97c0bf61783051cccf337a23ffcaf1ea054a08d7019da5` |

Pour réutiliser un checkout GGML à la révision épinglée, donner son chemin à CMake avec `-DQUANTBYSKILL_LLAMA_SOURCE=/chemin/du/checkout`. Pour CUDA, compiler les outils externes à la même révision de llama.cpp avec `GGML_CUDA=ON`, puis indiquer leur répertoire avec `--bin` et le nombre de couches à déporter avec `--gpu-layers`. Le test de cette version ci-dessous utilise l’inférence CPU.

## Lancer et lire la comparaison

```bash
ctest --test-dir build/native --output-on-failure
.venv/bin/python -m unittest discover -s benchmarks
scripts/verify-smollm2.sh results/smollm2-release
```

Choisir un nouveau répertoire de résultats pour chaque rejeu. Le script utilise huit fenêtres de calibration et huit fenêtres d’évaluation par partition, à contexte 128. Il évalue les recettes natives à cible d’octets et Q4_K_M ainsi que les candidats QuantBySkill. `QUANTBYSKILL_THREADS` règle le nombre de threads CPU. Chaque rapport JSON consigne le mode demandé et retenu, la référence native calibrée, la taille finale, la KL et la perplexité sur réserve, puis la décision. Le repli sur la référence native calibrée est un résultat valide. Le dernier JSON imprimé présente côte à côte les mesures de la recette retenue et de la référence.

L’option `--bench` de la commande de compression relève le prefill, la génération et le RSS côté hôte avec `llama-bench`. La durée de l’évaluation dans le rapport JSON mesure une autre charge. Un plafond d’octets limite la taille du fichier GGUF. Une cible de VRAM demande des mesures à contexte et concurrence représentatifs.

## Taille exacte

Le script teste aussi le solveur avancé avec un budget exact égal à la taille du Q4_K_M calibré. Ce choix rend la taille réalisable. Pour refaire cette étape seule après l’exécution universelle, choisir un nom de sortie neuf.

```bash
run=results/smollm2-release/universal
model=models/smollm2-135m/smollm2-135m-bf16.gguf
baseline="$run/stock-q4_k_m.gguf"
budget=$(stat -c '%s' "$baseline")

.venv/bin/python benchmarks/select_precision.py "$run/weights.json" "$model" \
  "$run/imatrix.gguf" "$baseline" results/exact-example.gguf \
  --quantizer build/llama-cpu/bin/llama-quantize \
  --log results/exact-example.log --budget-bytes "$budget" --exact-budget
build/native/quantbyskill validate results/exact-example.gguf
```

Cette étape vérifie les métadonnées, les types de tenseurs et le nombre d’octets. Pour établir la qualité d’une nouvelle recette à taille exacte, il faut la comparer sur un corpus réservé. Le script de reproduction vérifie aussi que le compresseur rejette un plafond d’un octet et écrit son rapport sans produire de modèle final.

## Résultat de la vérification de version

Sur la machine de validation (Intel Core i7-14700KF, Linux x86-64, build CPU, huit threads, contexte 128), les trois modes ont retenu la recette native calibrée à cible d’octets, à **105 999 904 octets**. Sa KL sur la réserve générale est de **0,025018**, pour une perplexité de **29,532406**. Sur la réserve métier d’exemple, la **KL vaut 0,023717** et la **perplexité 36,951644**. Les trois modes ont conservé la référence généraliste sur cet essai. L’export exact occupe **105 453 856 octets** et le plafond d’un octet a été rejeté.
