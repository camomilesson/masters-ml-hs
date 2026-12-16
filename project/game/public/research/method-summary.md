# GeoGuessr AI — presenter guide

Presentation companion: https://donde-game.vercel.app/how-it-works . Host: `/host`. Player QR: `/play`.

## Your 30-second explanation

“I’m trying to locate a street photo within mainland Spain. I started with simple coordinate baselines and ResNet features, then found that StreetCLIP was much better for retrieval. The final system turns a photo into an embedding, predicts coarse geographic-area probabilities, and uses those probabilities to softly rank a bank of reference photos. It retrieves five and returns the location of their weighted geographic medoid. The vision encoder is frozen; I trained the geographic classifier and built the retrieval/evaluation pipeline. In the game, my laptop runs that model live while the website coordinates everyone’s guesses.”

## A realistic five-minute run

- Before presenting: open the host, start the worker, check Ready, and keep the laptop plugged in/awake. Open `/how-it-works` in another tab. Have the notebook available as evidence, not as the main interface.
- 0:00–0:40: show QR and let everyone join. State the task and mainland-Spain assumption.
- 0:40–1:25: start round one; let students place and submit pins. The model predicts while they think.
- 1:25–2:10: reveal, compare errors and briefly open “Why this guess?”. Toggle reference locations and highlight the selected reference, which is exactly the model’s pin.
- 2:10–3:25: switch to How It Works. Walk through the five model steps and one saved example. Use the λ slider only if it helps explain the soft prior.
- 3:25–4:20: show the experiment progression and the three evaluation cards. Say clearly which model owns each result.
- 4:20–5:00: summarize the failure tail and limitations; take one question or play another round if time permits.

Three rounds are drawn randomly without replacement from all 1,816 mainland official-test photos. The model is frozen and these photos are excluded from its training references. You do not have to finish all three: after any reveal, “End demo here” shows final totals over the rounds actually played. The live game is an illustration, not a new benchmark.

## Understand training versus inference

### What was reused

StreetCLIP’s pinned pretrained **vision transformer** is the final image encoder. It is not a ResNet/CNN. The earlier ResNet18 experiments are CNN experiments; the final representation package is StreetCLIP ViT-L/14 (336-pixel input, 768-dimensional projected image embedding). We use the vision branch, not text prompts or a language-model reasoning chain. No StreetCLIP weights were updated in our final training.

### What we fitted

1. Training GPS coordinates are projected from WGS84 to AEQD east/north kilometres, so geographic KMeans has a meaningful metric space.
2. KMeans creates 60 geographic clusters using training coordinates only. These are learned areas, not autonomous communities or validation blocks.
3. A StandardScaler is fitted on training image embeddings. Multinomial logistic regression predicts the 60 area labels from the scaled features. C=1, lbfgs, max_iter=1000, tol=1e-4; it converged.
4. Store the reference embeddings, their area labels and WGS84 GPS coordinates. The latest eligible bank has 58,491 photos from 13,103 capture sequences.

### What happens for a new photo

1. RGB pixels → pinned resize/centre-crop/normalization → frozen StreetCLIP → 768 features.
2. Standardize those features for the logistic classifier and obtain 60 probabilities. Retrieval itself uses raw embeddings with cosine normalization, not these standardized features.
3. For every reference i:

   `score_i = cosine(query, ref_i) + 0.005 * log(max(P(area_i | query), 1e-12))`

4. Select the five highest combined scores. No hard exclusion of areas remains in this final model.
5. Compute inverse original cosine-distance weights, normalized to sum to one. If any distances are exactly zero, distribute weight only among the zero-distance matches.
6. For each of the five candidate locations, sum its haversine distances to the five neighbours, weighted by those weights. Pick the candidate with the smallest sum. This is the weighted geographic medoid.

**Key distinction:** the geographic probability changes retrieval ranking; the medoid uses original cosine distances for its weights. The chosen point can be reference 3 or 4, not necessarily reference 1. It is an actual training location, not an average of coordinates.

### Why λ=0.005 can matter

Cosine differences between similar images can be small. For area probabilities 0.5 versus 0.001, the log-prior advantage at λ=0.005 is `0.005 * log(500) ≈ 0.0311`, enough to outweigh a 0.02 cosine difference. We selected λ from seven predeclared development values. We did not tune it on the reserved holdout, and kept it fixed for the latest expansion. Neither area probabilities nor cosine scores are calibrated confidence in the final pin.

## Explain the experimental journey

All of these medians are on the same reused 2,000-image development set. Later stages have more training references and the choices are validation-selected.

| Stage | References | Median km | Lesson |
|---|---:|---:|---|
| Constant location | 6,396 | 314.8 | Image-free baseline |
| ResNet18 1-NN | 6,396 | 305.2 | Some close matches, poor overall localization |
| ResNet18 tuned ridge | 6,396 | 277.4 | Tuning alpha was not enough |
| ResNet18 MLP | 6,396 | 251.1 | Training median 45.4: clear generalization gap |
| Partial ResNet18 fine-tuning | 6,396 | 255.4 | Better than its matched frozen control (277.9), not the earlier MLP |
| ResNet18 tuned kNN | 6,396 | 260.6 | Neighbour count/aggregation change trade-offs |
| StreetCLIP 1-NN | 6,396 | 89.9 | Representation package mattered enormously |
| StreetCLIP hard geographic gate | 6,396 | 58.9 | Coarse geographic guidance helped |
| Expanded hard gate | 26,396 | 44.1 | More coverage helped |
| Expanded soft weighting | 26,396 | 37.4 | Guide rather than discard candidates |
| All-eligible soft weighting | 58,491 | 36.5 | Diminishing benefit from mostly extra views |

Do not call the ResNet→StreetCLIP change an architecture-only ablation: pretraining, capacity, architecture and input resolution all change. Do not conclude that fine-tuning generally fails from one conservative schedule. Raw-pixel/PCA, a CNN from scratch, augmentation studies and Optuna were not run.

## Know the evaluation identities

| Cohort | Exact model | Queries | Median / mean km |
|---|---|---:|---:|
| Development | Latest 58,491-reference soft | 2,000 | 36.5 / 120.0 |
| Reserved holdout | Previous 26,396-reference soft | 1,000 | 21.2 / 103.7 |
| Official test | Original 6,396-reference hard | 1,816 | 99.7 / 169.0 |
| Official test | Final 58,491-reference soft | 1,816 | 44.7 / 116.8 |

Never attribute 21.2 or 99.7 to the latest model. The frozen latest model now has a full official-test evaluation: median 44.7 km, mean 116.8 km, P90 333.6 km; 36.23% within 25 km, 52.59% within 50 km and 66.13% within 100 km. On identical test photos, its median is 54.9 km lower than the original model (approximate paired sequence-group bootstrap 95% interval for final minus original: [−68.7, −43.5] km). The test set was already used for the earlier evaluation and a few demo rounds; this is not a pristine untouched test. No fitting or tuning followed scoring. The current development within-25/100-km rates are 42.05% / 68.55%, and P90 is 390.6 km: large misses remain.

The fixed holdout comparison is useful because all three models saw the same 1,000 photos: original hard median 52.1, expanded hard 27.8, expanded soft 21.2 km. Soft-minus-expanded-hard median difference was −6.7 km, approximate paired 95% bootstrap interval [−9.9, −3.5]. It supports those changes on that selected sample. It does not evaluate the latest model or represent Spain’s population. Holdout coverage was uneven (Catalonia 235, Murcia 2, Castilla-La Mancha 4). The holdout is now exposed.

## Be ready for these questions

**Why a 1 km buffer?** Reduce near-location overlap. Hold-out IDs, entire capture sequences and nearby training photos are excluded. It changes coverage and does not guarantee complete visual independence. Query truth is used in splitting/scoring, not inference. This split design is not evidence that the predictor learns buffer-hole centres. As our prediction must be a training location, the buffer imposes a 1 km error floor on evaluated queries.

**Why is an old holdout score better than the latest validation score?** Different samples and geography. Compare models on identical queries, not absolute medians across cohorts.

**What about pretraining leakage?** StreetCLIP’s geotagged pretraining data are not independently audited here; overlap cannot be ruled out. Our split controls apply to our own reference bank, not the full external pretraining corpus.

**Why not train an end-to-end network?** We tried limited direct-coordinate heads and partial ResNet adaptation. In this study, pretrained geolocation-oriented features plus classical retrieval/geographic reasoning gave stronger results. This does not establish that all end-to-end approaches are inferior.

**Why not just return the most similar image?** Similar road scenes occur far apart. The area prior helps rank candidates, and the medoid chooses a geographically representative point among the retrieved set. Both can still be wrong.

**Is it confident?** We do not output a calibrated confidence interval. High visual similarity and high coarse-area probability can still lead to a bad location.

**Why 60 areas and five neighbours?** They came from development experiments. Each expansion refitted the geographic clusters and classifier on that training set. The latest expansion kept hyperparameters fixed, so its comparison measures more data plus those refits, rather than another tuning sweep.

**Did we train on every Spain image?** All eligible mainland official-training photos after protecting the evaluation IDs/sequences and 1 km buffers: 58,491 of 89,665 candidates. Evaluation photos remain excluded.

**Will it recognize a photo from another country?** Not reliably. The system assumes mainland Spain and has no out-of-scope detector; the bank forces a Spain-based answer.

**Are reference photos an explanation?** They show the actual candidates and selected training location used by retrieval. They are evidence of the mechanism, not a pixel-attention explanation or proof the model understood a road sign.

## Understand the game system

- Phones and projector are Vercel web views. They communicate with a server API; they do not have database secrets.
- Supabase stores the single active demo. Conditional version updates prevent concurrent submissions from overwriting one another.
- The laptop worker makes outbound HTTPS requests. It polls for jobs, sends a heartbeat and keeps the model loaded. It predicts once per round, regardless of class size.
- The worker gets the photo, not truth. It sends its coordinate guess and five metadata-free reference previews. Supabase stores those images privately, outside the frequently polled game JSON.
- Host/player snapshots hide guesses and truth until Reveal. Private reference images additionally require a host session and the current revealed round.
- Reset clears players/guesses, rotates internal session/round identifiers, removes old previews and rejects stale results. No room code is needed.
- Reconnecting players keep their signed browser identity within the same demo; resetting requires rejoining. The model appears offline after its heartbeat expires; the host can reveal incomplete rounds with confirmation.

## Final preparation

Open How It Works, check the worked example, and practise the 30-second explanation aloud. If you can explain “what is frozen?”, “what did I fit?”, “why not nearest-neighbour alone?”, “why is the medoid not the top match?” and “which model owns this score?”, you know the essential story. Use the notebook for detailed protocols and evidence; use the web page for the presentation.
