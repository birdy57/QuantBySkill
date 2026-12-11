# Bancs d’essai de QuantBySkill

[English](BENCHMARKS.md) · [Méthodes et protocoles](SCIENCE.fr.md) · [Reproduction CPU](REPRODUCTION.fr.md)

Les trois instantanés de recherche contiennent **45 rapports de mesures**. Un rapport peut couvrir plusieurs modèles, budgets ou contrôles. Ce catalogue en résume les principaux bancs. La version publique permet de rejouer la comparaison CPU sur SmolLM2-135M. Les autres mesures proviennent des archives historiques et requièrent leurs artefacts pour un rejeu identique.

## Validation du logiciel et comparaison CPU

| Banc | Mesure principale | Résultat et portée |
| --- | --- | --- |
| QuantBySkill 0.1.0, SmolLM2-135M, WikiText-2 | Compilation générique, tests de lecture GGUF, solveur et compression de bout en bout | 2 tests CTest et 23 tests Python. Les trois modes retiennent la référence calibrée à **105 999 904 octets** sous 106 Mo. L’export exact donne **105 453 856 octets** et le plafond d’un octet est rejeté. |
| SmolLM2-135M, méthodes natives CPU | Q4_0 et Q4_K_M avec et sans iMatrix, puis cible d’octets llama.cpp | Au budget exact de **105 453 856 octets**, la KL est de **0,035557** pour Q4_K_M calibré et de **0,023384** pour la sélection automatique llama.cpp. Ce résultat appartient au témoin natif. |
| SmolLM2-135M, allocation par tenseur | Proxy d’erreur des poids et proxy pondéré par les activations, à budget constant | Sur la réserve test, KL de **0,025846** avec le proxy poids, contre **0,035557** pour Q4_K_M calibré et **0,023384** pour le témoin natif automatique. Le classement change selon la référence. |
| SmolLM2-360M et OPT-125M, compensation | GPTQ face à l’arrondi simple (RTN), avec référence GGUF calibrée | Sur SmolLM2-360M, GPTQ réduit la KL de **26,7 %** face à RTN à un octet près. Le GGUF calibré reste devant dans cette comparaison locale. |

Les commandes et les empreintes des entrées du banc public figurent dans le [guide de reproduction](REPRODUCTION.fr.md). Les trois comparaisons CPU historiques ont leurs propres corpus et témoins.

## Fidélité universelle, stockage et débit

| Banc | Mesure principale | Résultat et portée |
| --- | --- | --- |
| Qwen3-1.7B Q8_0, face au fichier officiel | KL sur WikiText-2, C4 anglais et Wikipédia français, HellaSwag et débit RTX 4090 | **−32 à −33 % de KL** à **1 834 426 016 octets**. Les deux recettes font **286/512** sur HellaSwag et environ **355 jetons/s** en génération. |
| Qwen3-1.7B Q8_0, face à la quantification locale | Même effort de calibration et même taille de **1 834 426 400 octets** | **−17,2 % de KL** sur C4 anglais et **−16,7 %** sur Wikipédia française. La borne supérieure de perplexité dépasse la marge fixée. |
| Qwen3-1.7B Q4_0, optimisation des indices et échelles | KL à **974 200 864 octets** face à Q4_0 avec iMatrix | L’optimisation alternée réduit la KL de **6,57 %** sur C4 anglais et de **7,09 %** sur Wikipédia française. |
| Qwen3-1.7B IQ4_NL | Réglage court et contrôles ARC-Easy, BoolQ avec permutations et GSM8K en génération libre | La recette T à 24 pas gagne **3,33 % de KL en anglais** sur la réserve de consolidation. L’effet français reste incertain, et la qualification conjointe demeure ouverte. |
| Qwen3-1.7B IQ4_XS T | Stockage, préfill, génération, OpenBookQA, BoolQ et GSM8K face à IQ4_NL | **5,52 % de stockage** et **50 Mio de VRAM** économisés. Le prefill et certaines tâches restent en dehors des marges. |
| Transfert IQ4_XS T sur Qwen3-8B et 14B | Stockage, VRAM, perplexité, tâches et débit | **5,55 % de stockage** économisé aux deux tailles, et **226 Mio** et **418 Mio** de VRAM en moins sur les mesures respectives. Des critères de perplexité, de raisonnement ou de débit bloquent la qualification selon la campagne. |

## Langue, calibration et connaissances

| Banc | Mesure principale | Résultat et portée |
| --- | --- | --- |
| Priorité au français sur Qwen3-0.6B et Olala Mini 7A1B | KL et inférence native face aux GGUF officiels | Sur Olala, la calibration à 75 % de fenêtres françaises gagne **5,2 % de KL** sur Wikipédia française face à OVH, avec une borne appariée compatible avec un effet nul. La KL anglaise se dégrade. |
| Olala Q8_0 à octets exacts, avec et sans iMatrix | Échelles sur une sortie ou 195 tenseurs, contrôle français et anglais | Le réglage à 50 % de français gagne **7,6 % de KL** sur Wikipédia française face au réglage uniforme sur 195 tenseurs. Sur FLORES, le gain ponctuel de **1,8 %** reste incertain. |
| Olala, spécialisation médicale FR/EN | QCM et fidélité au BF16 avec Q8_0 et Q4 mixte | Le Q4 mixte médical obtient **127/622** en français et **423/878** en anglais, contre **127/622** et **416/878** pour le Q4 mixte général de même taille. Le résultat décrit ces QCM. |
| Olala, support hébergement et VoIP en français | Diagnostics appariés sur 64 tickets synthétiques, taille et VRAM du service | **45/64** pour le BF16 d’origine, **40/64** pour le Q8_0 safe2 officiel et **45/64** pour le Q4 mixte. Le Q4 occupe **5 386 Mio**, contre **6 984 Mio** pour le Q8_0. [Détails](SCIENCE.fr.md#olala-q4-en-hébergement-et-voip) |
| Volume et représentativité des données | **4 096 à 262 144 jetons**, plusieurs tirages et styles de textes sur Qwen3 et SmolLM2 | La règle de coût choisit le point à 4 096 jetons dans la configuration testée. Les tirages et le domaine changent les résultats. |
| Médical, comparaison de modèles | Qwen3-8B, Qwen3-14B, Qwen3.5-9B et MedPsy-4B | Sur le premier 8B, la calibration médicale améliore la KL de **10,5 %**, avec le même score global que le 8B généraliste face à MedPsy-4B. Sur le premier audit 14B, l’effet des recettes médicales à l’intérieur du même modèle reste incertain. |
| Médical, ablation confirmée au jalon 02 | Calibration seule, allocation seule, combinaison et hybride sur 799 questions FR/EN | **+9,40 points** à taille et VRAM identiques. La calibration seule apporte **+6,89 points** et l’ajout de l’allocation après calibration **+2,51 points**. Les comparaisons à mémoire réduite et les compétences transversales gardent leurs propres critères. |

## Agents et décisions conditionnelles

| Banc | Mesure principale | Résultat et portée |
| --- | --- | --- |
| Qwen3-14B, réplication MCP du jalon 01 | Succès strict, ablation et débit sur RTX 4090 | **191/192 contre 180/192** à taille et VRAM égales. L’ablation sur 96 autres tâches passe de 90 réussites pour le généraliste à 91 avec calibration seule et à 96 avec allocation ou combinaison. |
| Qwen3-14B face à xLAM-2-3B fine-tuné | Audit de 64 tâches, VRAM, prefill et génération | **64/64 contre 15/64** strictes, **6 082 contre 6 502 Mio**, **98,9 contre 96,0 jetons/s** en génération. xLAM lit le prompt plus vite et son débit concurrent de génération est supérieur. |
| Nouveaux serveurs et échecs du BF16 | Transfert à des familles inédites et rejeu avec le modèle original | Les deux variantes du jalon font **48/96** sur l’audit de nouveaux outils. Le BF16 réussit une partie des publications difficiles, tandis que certaines familles restent difficiles pour lui. |
| Profilage par capacité, autocorrection et interventions | Historiques identiques, ablations de projections et injections BF16/GGUF | Les sondes isolent des différences de sélection, d’arguments et de récupération. Les restaurations ciblées des blocs 18, 22 et 28 n’établissent aucun gain fonctionnel. |
| Divergences de décision et marges | Rejeu causal, puis **2 016 tâches** pour éprouver le signal de GuidedQuant | Remplacer la décision divergente récupère **11/11** opérations, pour un seuil d’ouverture fixé à 12. Les gradients prédisent mieux l’amplitude des perturbations que leur direction utile. |
| Courbure et recherche directe | Prédiction signée, variations mesurées, échanges conditionnels et tirage au hasard | Le second ordre corrige le signe dans **12/12** directions sur le diagnostic. Il ne conduit pas à de meilleures recettes dans l’espace testé. |
| G20 ciblé à octets égaux | Comparaison au natif et au contrôle randomisé, essais hors mandat comptés séparément | **198/240**, contre **146/240** pour le natif et **177/240** pour le randomisé. Le garde-fou d’autorisation écarte le candidat. |
| G20 sans surcoût IQ1_M et G25 compensé | VRAM de service à huit conversations et écritures vérifiées | **−10,16 %** et **−12,04 %** de VRAM face à F pour deux recettes différentes. Elles réussissent respectivement **24/48** et **3/48** écritures légitimes sur le développement conditionnel, contre **40/48** pour le BF16. |
| Contrastes conditionnels à historique fixé | Quadruplets, rejet serveur, contrôles brut et protégé, échanges réversibles | Une phrase d’ouverture fait passer G20 natif de **14/16 à 0/16** propositions d’écriture légitime. Les échanges ne franchissent pas les critères de confirmation. |

Ces évaluations d’agents utilisent des environnements de test isolés. Les tentatives interdites restent comptées quand le simulateur bloque l’écriture.

## Sélection, formats et noyaux expérimentaux

| Banc | Mesure principale | Résultat et portée |
| --- | --- | --- |
| Moteur adaptatif sur Qwen3-1.7B | Cible llama.cpp, meilleurs préréglages, aléatoire, solveur et sélection progressive sous même plafond | Les **cinq politiques** retiennent la même référence native calibrée dans les trois modes. Les mesures portent aussi sur le coût et le regret de sélection. |
| MixCal diagonal et rejeu d’allocation différentielle | Statistiques de calibration et ablations à budget constant | Le pilote MixCal baisse la KL anglaise et échoue à la marge de lecture. Le rejeu des échanges médicaux sur nouvelle réserve ne confirme pas le gain historique. |
| Codecs intratenseurs et GRAM | NZ_Q3_R2, NZ_MIX4, budgets régionaux, covariances par blocs et choix de précision à taille constante | Les pilotes comparent les erreurs locales, les logits et le coût réel des encodages. Les gains sont propres aux tenseurs, aux profils et aux comparateurs. |
| Dictionnaires AQLM et modèle CPU complet | Préfixes additifs, sélection sur SmolLM2 et mesures directes à 2, 2,5 et 3 bits | La campagne du modèle complet profile **272 tenseurs** et génère **633 archives** pour 211 matrices. Elle mesure séparément le rejeu FP32 et le coût des noyaux AVX2. |
| Partage inter-tenseurs et transformations équivalentes | Dictionnaires ou bases partagés, rotations Q/K et V/O, réencodage et recalibration | Les expériences mesurent les coûts réellement sérialisés et la fidélité après transformation. Une amélioration sur une projection ne garantit pas un meilleur GGUF complet. |
| Noyaux AVX2, placement et orchestration | Calcul scalaire, accumulation groupée, transitions réversibles et latence | Pour trois tenseurs du pilote MIX4, le premier gain de KL est mesuré face à IQ4_NL, alors que le produit mixte reste plus lent dans les mesures isolées. |
| Compression entropique | Transposition et compression sans perte des trames, vérifiées par SHA-256 | Le gain de stockage est de **3,30 à 3,32 %** sur deux GGUF calibrés. Le chemin de décodage est mesuré séparément. |

## Provenance

Le recensement de **45 rapports** porte sur les documents de résultats archivés dans `research/benchmarks/` aux commits `182c074`, `11ddd1a` et `2bc6d4f`. Il exclut les guides de reproduction et les protocoles, et déduplique les rapports communs aux branches. Les essais, modèles, corpus, réglages, mesures brutes et verdicts complets restent dans les archives correspondantes. [Périmètre des résultats publiés](SCIENCE.fr.md#état-de-la-reproduction)
