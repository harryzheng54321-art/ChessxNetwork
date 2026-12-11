# Investigating a network-based approach to chess; piece-square interaction graphs for characterising chess games and player stylometry (ONGOING PROJECT)

## Abstract

This project aims to further explore the utility of a network-based approach towards the science of chess, in particular in characterising chess games and stylometry of chess players. Network-based features were extracted from piece-square interaction graphs, based off of a custom-built definition of 'influence' which was intended to more completely capture squares that were controlled by a given piece compared to what it was literally attacking (under the traditional understanding of the term). This network feature set was then compared with a 'conventional feature set', adapted from the work by Mehdiyev (2025). The dataset used involved 815 chess games taken from classical tournaments between 2016-7 amongst the top Grandmasters at the time. Various exploratory feature comparison techniques were used, including Spearman correlation, Principal Component Analysis (PCA), and Ridge Regression. This identified that whilst there was some overlap amongst network/conventional features, particularly in relation to influence density and material exchange value (measures of the higher level concept of 'simplification'), there were also several network features that were not described/predicted well by conventional features. Additionally, Gaussian Mixture Models (GMM) were trained, following PCA, for both network, conventional and combined representations, and the cluster assignments between network and conventional models evaluated using the Adjusted Rand Index (ARI) was found to be just 0.014 (suggesting very little alignment), despite moderate bootstrap stability (bootstrap ARI = 0.627). Beginning to explore whether network features were actually useful, being perhaps somehow more fundamental than conventional features, it was found, however that all feature representations had limited predictive utility when identifying players from unseen tournaments using Random Forest and Logistic Regression supervised learning models (with the best model performing at 9.72% balanced accuracy compared to baseline of 5.26%). As a descriptive tool, however, the player component profiles for network features often seemingly corroborated with accepted perceptions of players; for example, Tomashevsky and Adams were found to be involved in more stable and structurally connected games, suggesting more positional play, whereas Vachier-Lagrave was found to play in games which involved more highly volatile and fragile positions, reflecting his combative style. The results given are still only preliminary analyses, and further exploration is required. For example, no engine-based features have been incorporated yet, although commonly used in feature-engineering machine learning to quantify chess style. Additionally features were aggregated at the game level, which likely lost some information, which aggregating at the phase level (opening, middlegame, endgame) might do a better job at preserving. The dataset used was also fairly limited, as there was limited variation in skill, time control and eras.

## Background

### Network Science in Chess
The science of chess is considered by some to be a potentially very interesting field, given the potential for such large datasets, as well as the cultural importance of empirically understanding chess (e.g. development of Deep Blue in the late 1990s). Whilst a lot of current research is centred around psychology involved in playing chess, or in a ruthless pursuit of stronger engines, an arguably neglected area is a more quantifiable but still interpretable understanding of the game, as an extension beyond concepts built from human experience.

An interesting angle is to look at the game from one lower level of abstraction, in terms of chess positions as graphs. Exploration in this field is still fairly underdeveloped. The main inspiration for this project was 'Fragility of Chess positions: Measure, Universality and Tipping Points,' (Barthelemy, 2025). This idea of describing a chess game as interaction graph of pieces (piece-piece graphs) was, and remains, still fairly unexplored.

On a personal scale, this was immediately intriguing, as being a chess player, I naturally thought to extend it to some sort of bipartite piece-square graph, to better capture some high-level notion of space. The idea of fragility in terms of tipping points was also interesting, though I still wonder how this might apply to e.g. Carlsen's famous squeezing games, where there is perhaps no noticeable change in delta.

This project looks to explore these piece-square graphs further, and network science in general in relation to characterising chess games and player styles.

### Quantifying Chess Style
Attempts to quantify chess style usually come under two categories:

1. **Classic ML w/ Feature Engineering**

e.g.
Mehdiyev (2025) - Random Forest on game-structure, material dynamic, positional, king safety, move quality, engine alignment and strategic orientation features; 54% accuracy (into 4 styles)
Ye (2025) – Various feature selection methods (e.g. RF, RFE, LASSO) followed by PCA, using positional and game-based features; 50% accuracy (4 styles)
Lequenne (2025) - PCA/K-means clustering using Stockfish NN data; found meaningful clusters despite small data set
Kalagara (2024) – Logistic regression/neural network using 8 features e.g. game length, number of central pawns etc., 53.5% blind reidentification for 5 players

Jayasekara (2018) – Evaluation of clustering methods and classifiers for this standard pipeline; identified GMM w/ EM  with a Random Forest Classifier. Model of 58% accuracy

Conclusions:
- Hand-crafted feature extraction has demonstrated success in creating meaningful clusters.
- However, still has lots of space to improve in terms of accuracy
- Many features, incl. ‘positional’ ones, are predominantly engine-based, or game-based (i.e. game length, material count etc.) -> which conceptually seems to struggle to capture strategic concepts involved in style

2. **Deep Learning**

e.g.
McIlroy-Young et al. (2021) – Transformer-based approach to stylometry; 98% accuracy among thousands of candidate players given 100 games, generalising across skill levels

Sogliuzzo et al. (2026) – Maia-2 and MCTS; Jensen-Shannon divergence of max. 0.069 and min. 0.101
Monroe et al. (2026) – Introduces ‘Chessformer’, designed to simultaneously increase task performance (human move prediction – 57%) and human compatibility (interpretability of machine – demonstrated with transcoders that reveal both tactical motifs and key squares)
Carlson (2026) – Maia-3, disentangled from playing strength; player-move prediction of 68% by Stockfish-augmented base model.

Conclusions:
- In terms of player identification or emulating player styles, deep learning has shown substantially better predictive performance over feature engineering
- Monroe et al. (2026) propose a more interpretable form of these deep learning models, that appears to show both tactical and positional understanding of chess
- However, Chessformer is a) not primarily designed for stylometry but rather player-move prediction; b) interpretation is post-hoc, which comes with its own risks of reliability; and c) requires a lot of training data.

### Research Gap

Approaching the science of chess from a network theoretic lens is still very experimental. It would therefore be useful to establish whether it really offers something that conventional features do not. This could be in looking for correlations between features, though this still wouldn't necessarily mean network features can actually give something different that is useful. An alternative, therefore, is in this field of stylometry; given feature-based models don't perform particularly amazingly, and have this notable lack of properly 'positional' features, a network approach could already bring something new to the existing baseline. The potential utility later down the line could also be in creating something that is genuinely interpretable and lightweight, in contrast to deep learning models, that could be used to identify weaknesses in your own style. Of course, if it turns out that network features don't offer anything substantially new, it would provide a different angle on the game of chess, as something that is already well-described by higher levels of abstraction.

## [Methodology](METHODOLOGY.md) 

## [Preliminary Findings](RESULTS.md)

## Further Exploration

A lot more work on this project can still be done. Firstly, the current conventional feature set only contains game-based features; the whole dimension of engine-based features (accuracy, measures of sharpness in a position) has initially been completely overlooked. This would be a clear next step to explore.

Additionally further decisions need to be made in terms of aggregating features towards a game level, whether more specific extractions of e.g. per phase (opening/middlegame/endgame) etc.

The analysis can also be tested on different datasets, across eras, chess levels and time controls, which may offer different perspectives (since top level chess in recent decades has arguably become more standardised in terms of everyone's approach to the game, perhaps)

These are only some angles that could be explored further, more are mentioned directly in the other documentation.

## References

### Papers

- Barthelemy, M. (2025). *Fragility of chess positions: Measure, universality, and tipping points*. Physical Review E, 111, 014314. [https://doi.org/10.1103/PhysRevE.111.014314](https://doi.org/10.1103/PhysRevE.111.014314)
- Carlson, J. (2026). *Elo-Disentangled Player-Style Embeddings for Human Chess via Rating-Conditioned Residual Move Model*. arXiv preprint, arXiv:2606.25176. [https://arxiv.org/abs/2606.25176](https://arxiv.org/abs/2606.25176)
- Jayasekara, M. G. P. B. (2018). *Classification of Chess Games and Players by Styles Using Game Data*. Master's dissertation, University of Colombo School of Computing. [Full text](https://dl.ucsc.cmb.ac.lk/jspui/bitstream/123456789/4219/1/2014MCS033.pdf)
- Kalagara, A. (2024). *Predictive Modelling of a Chess Player's Style Using Machine Learning*. National High School Journal of Science. [Full text](https://nhsjs.com/2024/predictive-modelling-of-a-chess-players-style-using-machine-learning/)
- Lequenne, V. (2025). *Characterizing Chess Player Styles with Neural Network Embeddings from Stockfish*. Master's thesis, Université catholique de Louvain. [https://hdl.handle.net/2078.2/42841](https://hdl.handle.net/2078.2/42841)
- McIlroy-Young, R., Wang, R., Sen, S., Kleinberg, J. and Anderson, A. (2021). *Detecting Individual Decision-Making Style: Exploring Behavioral Stylometry in Chess*. Advances in Neural Information Processing Systems, 34. [https://arxiv.org/abs/2208.01366](https://arxiv.org/abs/2208.01366)
- Mehdiyev, S. (2025). *Data-Driven Chess Typology: A Computational Approach — Machine Learning Classification of Player Types Based on Game Data*. Master's thesis, Uppsala University. [University repository](https://uu.diva-portal.org/smash/record.jsf?pid=diva2:1977201)
- Monroe, D., Eilender, G., Chalmers, P., Tang, Z. and Anderson, A. (2026). *Chessformer: A Unified Architecture for Chess Modeling*. International Conference on Learning Representations (ICLR). [https://arxiv.org/abs/2605.19091](https://arxiv.org/abs/2605.19091)
- Sogliuzzo, L., Rautureau, A. and Piette, E. (2026). *Toward Modeling Player-Specific Chess Behaviors*. arXiv preprint, arXiv:2605.11893. [https://arxiv.org/abs/2605.11893](https://arxiv.org/abs/2605.11893)
- Ye, Z. (2025). *Game-based Quantification of Chess Player Types*. Master's thesis, Uppsala University. [Full text](https://uu.diva-portal.org/smash/get/diva2:1966853/FULLTEXT01.pdf)

### Data

- PGN Mentor (n.d.). *Download PGN Files — Tournament Archive*. [https://www.pgnmentor.com/files.html#events](https://www.pgnmentor.com/files.html#events)

## Acknowledgments
Some of the code in this repository was developed with AI assistance. All generated code was reviewed and verified by the author. Additionally, parts of the documentation were formatted with the help of AI.

