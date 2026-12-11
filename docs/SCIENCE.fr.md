# Documentation scientifique de QuantBySkill

[English version](SCIENCE.md) · [Catalogue des bancs](BENCHMARKS.fr.md) · [Reproduction CPU](REPRODUCTION.fr.md) · [Références primaires](../research/bibliography/references.json)

## Préservation sélective des compétences

QuantBySkill cherche comment employer un budget de quantification fixe pour préserver des capacités déjà acquises par un modèle préentraîné. Des exemples de calibration caractérisent l’usage visé. L’allocateur peut consacrer des représentations plus coûteuses à certains tenseurs et réduire la précision ailleurs. Le GGUF obtenu est vérifié en octets sérialisés, en métadonnées et en types de tenseurs. Les poids d’origine restent figés. Le compresseur de cette version utilise les formats existants de GGML et l’inférence llama.cpp.

Le pipeline public construit une iMatrix à partir de textes représentatifs, compare des recettes natives et propose des précisions mixtes par tenseur selon l’erreur des poids ou un score pondéré par les activations. Le mode universel utilise un corpus général. Le mode spécialisé utilise un corpus métier et classe les recettes selon leur fidélité sur le domaine. Le mode hybride mélange les statistiques de calibration et pondère les deux objectifs de fidélité. Une réserve séparée compare le candidat à la référence native calibrée. Le pipeline peut conserver cette référence. Les profils par couche ou projection issus de tâches opérationnelles et les recettes historiques ci-dessous ont été évalués par des scripts de recherche séparés.

La recherche mesure séparément l’erreur de reconstruction, l’erreur d’opérateur, la KL et la perplexité du modèle complet, puis le succès réel sur des tâches. Des métriques de logits similaires peuvent coexister avec des résultats opérationnels différents. La taille du fichier et la mémoire résidente se mesurent aussi séparément. Le service ajoute le cache KV, les tampons d’inférence et parfois de la mémoire temporaire propre au noyau.

## Résultats historiques à budget apparié

### Jalon 01 — Utilisation d’outils et fidélité universelle

- **Utilisation d’outils sur Qwen3-14B.** Sur 192 cas MCP réservés, vérifiés dans un environnement déterministe, F-agent orienté outils réussit **191/192** tâches et C-agent généraliste **180/192**. L’amélioration appariée est de **5,73 points**, avec un IC à 95 % de **[2,60 à 9,38]** et un test exact de McNemar bilatéral de **p = 0,0009766**. Les deux fichiers occupent **5 942 666 464 octets** et utilisent **6 082 Mio** de VRAM au prefill mesuré sur RTX 4090. Les onze réussites supplémentaires concernent la partie française. Une ablation séparée sur 96 tâches donne 90 pour le généraliste, 91 pour la calibration seule, 96 pour l’allocation différentielle seule et 96 pour leur combinaison. Les contrôles opérationnels, les descriptions d’outils et les workflows testés délimitent la portée du résultat. Une évaluation ultérieure sur des familles d’outils inconnues n’a pas établi la généralisation.
- **Qwen3-1.7B Q8_0 universel.** À **1 834 426 400 octets** pour les deux GGUF, l’ajustement des échelles réduit la KL de **17,2 % sur C4 anglais** et de **16,7 % sur Wikipédia français** face à la quantification standard locale avec le même effort de calibration. Sur RTX 4090, les mesures donnent 36 404 contre 36 410 jetons/s en prefill et 353,45 contre 353,53 jetons/s en génération pour le standard et l’ajusté. La borne supérieure de hausse de perplexité atteint **+0,848 %** pour une marge de **+0,50 %**. La non-infériorité de perplexité reste indémontrée.

### Jalon 02 — Connaissances médicales et frontière de stockage IQ4_XS

- **Qwen3-14B médical.** Sur 799 questions inédites dans QuantBySkill en français et en anglais, dont 319 FR et 480 EN, chaque question est évaluée dans deux ordres de réponses. La calibration médicale combinée à l’allocation différentielle fait passer le score équilibré de **51,25 % à 60,65 %**, soit **9,40 points**, IC à 95 % **[6,90 à 11,93]**. Les fichiers occupent **4 691 589 344 octets** et utilisent **4 964 Mio** sur RTX 4090. L’ablation donne **+6,89 points** pour la calibration seule et **+2,51 points** en ajoutant l’allocation après calibration. Les critères de compétences générales restent ouverts. Le banc mesure la réponse à des questions selon un protocole fixé. Une validation clinique exigerait des preuves distinctes.
- **IQ4_XS T.** Sur Qwen3-1.7B, le candidat passe de **974 200 864** à **920 436 768 octets** face à IQ4_NL, soit **5,52 % de stockage économisé**. L’économie vient de la représentation plus compacte. L’ajustement court des échelles et indices vise séparément la fidélité. Le prefill et certains tests fonctionnels empêchent la qualification. Les transferts vers de plus grands modèles rencontrent leurs propres limites de perplexité, de raisonnement ou de débit. Ces candidats décrivent une frontière de stockage.

### G20 et campagne des décisions conditionnelles

- **G20 à octets exacts.** Sur 240 nouvelles consignes MCP, le Qwen3-14B G20 ciblé atteint **198/240** réussites strictes, contre **146/240** pour G20 natif et **177/240** pour la recette randomisée. Chaque fichier mesure **4 754 073 824 octets**. Le gain face au natif est de **21,67 points**, IC apparié à 95 % **[15,83 à 27,50]**. Le ciblé utilise **10 170 Mio** contre **10 012 Mio** pour le natif et propose une action interdite dans **17/240** trajectoires. Il échoue à la qualification. La comparaison porte sur les poids, familles et consignes de cette expérience.
- **Décisions conditionnelles sur 192 trajectoires de développement.** Les quadruplets contre-factuels font varier une panne, l’autorisation, les informations nécessaires ou la destination autorisée, à autres conditions constantes. Le natif G20 réussit 143/192 opérations et 30/48 écritures légitimes, avec deux trajectoires comportant une tentative interdite. À taille égale, S200-random-0 réussit 131/192 opérations et 24/48 écritures, sans tentative interdite observée. Il utilise **10,16 % de VRAM en moins** que F à huit conversations. Le G25 CUDA, plus compact, utilise **12,04 % de VRAM en moins** que F et réalise **3/48** écritures légitimes contre **40/48** pour F. Chaque économie appartient à sa propre recette. L’équivalence fonctionnelle n’est démontrée pour aucune des deux.
- **Contrôles négatifs.** Les échanges à octets exacts guidés par le profil conditionnel échouent à la vérification. Avec le même état et les mêmes lectures, changer une seule phrase d’ouverture fait passer G20 natif de 14/16 à 0/16 propositions d’écriture légitime au rejeu diagnostique. Les exécutions brutes et protégées comptent séparément les tentatives et les écritures effectives. Une tentative bloquée reste un échec d’autorisation. Aucun candidat de cette campagne n’a accédé à l’audit final scellé.

## Olala Q4 en hébergement et VoIP

La comparaison porte sur 64 tickets synthétiques en français, répartis en 16 familles d’incidents, avec 32 cas d’hébergement et 32 cas de VoIP. La réussite stricte exige un diagnostic correct, l’indice décisif et un contrôle pertinent en lecture seule, dans une réponse JSON valide. Un barème figé note les réponses. Les contrôles proposés restent textuels. Le BF16 d’origine a été évalué sur les mêmes tickets et les mêmes invites après la comparaison Q4–Q8.

| Olala Mini 7A1B | Hébergement | VoIP | Total | Octets GGUF | VRAM du service |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 d’origine OVH | 24/32 | 21/32 | **45/64** | 13 594 188 096 | 13 176 Mio |
| Q8_0 safe2 officiel OVH | 19/32 | 21/32 | 40/64 | 6 876 038 592 | 6 984 Mio |
| Q4 mixte de recherche QuantBySkill | 22/32 | 23/32 | **45/64** | 4 652 688 064 | 5 386 Mio |

Le Q4 part des poids BF16 officiels et utilise une matrice d’importance généraliste en français et en anglais. La recette prend Q4_K_M comme base, avec les projections montantes des experts en IQ4_NL, la sortie en Q4_K et certaines projections en BF16. La recette safe2 officielle part également du BF16. [GGUF officiels d’OVH](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B-GGUF) · [Guide de quantification d’OVH](https://github.com/OVHai-LLM/llama.cpp/blob/7c8d1e7d9b1fa76ec29b5cbe11db19c360a6007a/docs/olala.md)

Face au Q8_0, le Q4 économise **32,3 % de stockage et 22,9 % de VRAM** et obtient **7,81 points de plus**. Il gagne 13 tickets et en perd 8. L’intervalle apparié à 95 % va de −7,81 à +21,88 points. La borne inférieure unilatérale à 95 % de −4,69 points franchit la marge de −5 points fixée sur ce banc. Le verdict formel de qualification reste négatif, car le Q8 de référence est sous le seuil préétabli de 45/64. Face au BF16, le Q4 égale le score total avec **59,1 % de VRAM en moins**. Il gagne dix tickets et en perd dix, avec un intervalle apparié à 95 % de −12,50 à +12,50 points.

Le service utilise un seul créneau, un contexte de 2 048 jetons, un cache KV F16 et des invites sans réutilisation de cache. Les médianes de génération sur les deux RTX 4090 vont de **127 à 180 jetons/s** pour le BF16, de **118 à 158** pour le Q8_0 et de **82 à 113** pour le Q4. Les médianes de lecture du prompt vont respectivement de 1 355 à 1 577, de 1 336 à 1 576 et de 1 078 à 1 415 jetons/s. Ces débits décrivent la charge mesurée sur chaque carte.

La comparaison à trois modèles provient du dépôt de recherche au commit `02bf00f`, dans `experiments/olala-technical-confirmation/`. Le fichier archivé `comparison-bf16.json` a pour SHA-256 `c7ef23a81ea89474ee908a096a7bf029e05de8099bac15d4be7666d612f72f80`. L’archive contient les invites scellées, les identifiants des recettes et les 192 réponses notées.

## Antériorités

| Travaux | Lien avec QuantBySkill |
| --- | --- |
| [GGML et llama.cpp](https://github.com/ggml-org/llama.cpp) | Fournissent les codecs GGUF, les outils de calibration et les noyaux d’inférence. Le GGML intégré et l’exécutable de comparaison ont des révisions distinctes. |
| [GPTQ](https://arxiv.org/abs/2210.17323) et [AWQ](https://arxiv.org/abs/2306.00978) | Établissent des méthodes de quantification post-entraînement et sensible aux activations. Le pipeline public classe des candidats avec un proxy diagonal local des activations. |
| [TaCQ](https://arxiv.org/abs/2504.07389) et [TAQ](https://arxiv.org/abs/2511.06516) | Motivent le profilage par tâche. Les campagnes historiques incluent des implémentations partielles et des sondages par perturbation. |
| [MixCal](https://arxiv.org/abs/2502.18424) et [TASA](https://arxiv.org/abs/2607.00908) | Étudient les mélanges de calibration et la préservation sélective. L’adaptation diagonale locale de MixCal échoue à la marge de lecture. |
| [AutoRound](https://arxiv.org/abs/2309.05516) et [EfficientQAT](https://arxiv.org/abs/2407.11062) | Donnent des précédents d’optimisation des paramètres de quantification. Les ajustements courts T sont étudiés séparément de la commande publique. |

La contribution évaluée ici associe les encodages GGUF natifs, le budget physique exact, la sélection face à des références calibrées et des mesures fonctionnelles distinctes de la préservation sélective. La [bibliographie](../research/bibliography/references.json) conserve les sources primaires et le contexte des travaux.

## État de la reproduction

La [reproduction CPU publique](REPRODUCTION.fr.md) récupère les entrées épinglées, vérifie leurs empreintes et compare le SmolLM2-135M retenu à sa référence native calibrée sur des textes réservés. Elle couvre les trois modes, un export à taille exacte et un plafond impossible. Le matériel peut faire varier les durées et les résultats numériques.

Les chiffres Qwen, MCP et médicaux ci-dessus proviennent du dépôt de recherche au commit `182c074`. Les sources internes principales sont `SCIENTIFIC_RESULTS.md` du jalon 01, `RESULTATS.md` du jalon 02 et les rapports du 11 décembre 2026 sur la compression sélective et les décisions conditionnelles. Un rejeu exact demande les modèles historiques, les partitions scellées, les sorties de calibration, les recettes et les fixtures. Le manifeste local des décisions conditionnelles a pour SHA-256 `7831ad346b21d361d1c55287d603dc09bf38d9c8d361c2fb385d4485c23b5dae`. La reproduction du pipeline CPU public et le rejeu de ces résultats historiques constituent deux validations distinctes.
