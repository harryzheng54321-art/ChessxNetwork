# Preliminary Findings

## 1. Exploratory Analysis
### a. Spearman Correlation
<p align="center">
  <img src="output/results/exploratory/cross_correlation.png"
       width="95%">
</p>

<p align="center">
  <em>Figure 1. Spearman correlation matrix for the 25
  network features showing the strongest associations
  with conventional features.</em>
</p>

The most notable feature-pair correlations were:

| Conventional Feature | Network Feature | Spearman ρ |
|---|---|---:|
| Material captured (White) | Active node fraction (std.) | 0.918 |
| Material captured (White) | Active node fraction (mean) | -0.892 |
| Material captured (White) | Attack-defence balance shift (std.) | 0.863 |
| Material captured (White) | Maximum square PageRank (max.) | 0.846 |

- This makes sense, since capturing pieces has a direct impact on the number of nodes remaining in the position. As a result, e.g. a negative correlation between mean active node fraction is due to the decreased network participation (i.e. increased isolated nodes) from the simplification of a game.
- The correlations show that several network features capture relatively similar high-level chess ideas as conventional features.
- However, correlation between pairs alone is not conclusive for feature redundancy.

[Full correlation matrix](output/supporting/exploratory/spearman_cross.csv)

### b. Principal Component Analysis

<p align="center">
  <img src="output/results/exploratory/pca_comparison.png"
       width="95%">
</p>

<p align="center">
  <em>Figure 2. Projection of games onto the first two
  principal components of each feature representation.</em>
</p>

| Representation | PC1 | PC2 | Cumulative Variance |
|---|---:|---:|---:|
| Conventional | 19.4% | 15.2% | 34.6% |
| Network | 44.2% | 13.4% | 57.6% |
| Combined | 34.6% | 12.4% | 47.0% |

- Importantly, the network representation captured a lot more of the variance solely w/in PC1, which suggested a greater overlap in characterising a chess game for many of the network features used.
- Key features in PC1 included mean network volaitility, active node fraction and fragility; whilst PC2 strongly described by average path length, diameter and influence density.
- These suggest that there were two main structural dimensions for the network representation - measures of structural stability in PC1, and of network connectivity in PC2.

- Notably, as you can see on the visualisations, there were no clearly defined groupings in any representation, which perhaps suggests that chess games operate more on continuous variables than any discrete characteristics.

[All PCA coefficients](output/supporting/exploratory/pca_loadings.csv)

### c. Ridge Regression

| Measure | Value |
|---|---:|
| Mean R² | 0.507 |
| Median R² | 0.559 |
| Minimum R² | 0.020 |
| Maximum R² | 0.891 |
| Features with R² below 0.5 | 29 (42.0%) |
| Features with R² below 0.2 | 8 (11.6%) |

The 4 most and least predictable network features were:

| Network Feature | OOF R² |
|---|---:|
| Influence density (mean) | 0.891 |
| Active node fraction (mean) | 0.873 |
| Defence edges (mean) | 0.852 |
| Network volatility (mean) | 0.824 |
| Absolute shift in maximum piece betweenness (max.) | 0.082 |
| Maximum square betweenness (max.) | 0.074 |
| Absolute shift in maximum square betweenness (max.) | 0.071 |
| Attack-defence balance shift (mean) | 0.020 |

- Conventional features were fairly successful at predicting more generic measures of influence, connectivity and stability of a position.
- Notably, features describing ideas of structural importance (centrality), and more extreme structural changes were less predictable.
- This begins to indicate that more subtle concepts of strategic/positional value of certain squares are more readily constructed by network features and missed by conventional features.
- However, a low $R^2$ does not by itself indicate that the concepts captured are necessarily overlooked strategic information in a chess game, as the inability to be captured by ridge regression linear models could simply be due to noise/more complex nonlinear relationships - so whilst certain network features are perhaps not redundant, they still might not be useful.

## 2. GMM

### a. Model Selection

| Representation | PCA Dimensions | Components (K) | Covariance | BIC |
|---|---:|---:|---|---:|
| Conventional | 17 | 3 | Full | 35819.22 |
| Network | 17 | 4 | Diagonal | 46123.98 |
| Combined | 31 | 3 | Full | 80357.79 |

- Network representation favoured 4 components and a diagonal covariance structure whereas both conventional and combined representations favoured 3 components and full covariance matrices.
- Note that BIC values were used for model selection w/in each representation, not for comparison between representations (given different feature spaces).

### b. Component Profiles

Used to interpret characteristics of each component, w/ feature values represented as weighted mean of membership.

For conventional representation:

| Feature | C0 | C1 | C2 |
|---|---:|---:|---:|
| Number of games | 201 | 544 | 70 |
| Game length (moves) | 43.41 | 44.54 | 30.07 |
| Opening length (moves) | 16.17 | 17.88 | 18.15 |
| Middlegame length (moves) | 6.44 | 13.05 | 7.75 |
| Endgame length (moves) | 20.81 | 13.62 | 4.17 |
| White minor-piece development occurred | 100% | 100% | 65.4% |
| Black minor-piece development occurred | 100% | 100% | 62.5% |
| Symmetric castling | 19.3% | 100% | 43.2% |
| White queen lifetime (moves) | 22.29 | 30.84 | 25.90 |
| Material captured by White | 26.98 | 24.66 | 15.32 |

- **C0** - Games characterised by long endgames, shorter queen lifetimes and greater material exchange, with relatively infrequent symmetric castling.
- **C1** - Conventionally developed games, w/ complete minor-piece development, symmetric castling and a comparatively long middlegame.
- **C2** - Shorter games, often w/out complete minor-piece development, relatively little simplification andlimited endgame play.

- Several binary features appeared particularly important in distinguishing certain components, potentially contributing to the stability of the resulting clusters.

[Complete conventional component profiles](output/results/gmm/game_component_profiles.csv)

- **CO** - shorter games, w/out complete development and relatively little simplification.
- **C1** - typical same-side castling complex battles, w/ a lot of time spent in the middlegame.
- **C2** - Long endgame grinds, but rarely same-side castling - either due to early simplification, or complex opposite-side castling games
- Several binary features were most important to separating certain components, perhaps affecting stability of resulting clusters.

[Complete conventional component profiles](output/results/gmm/game_component_profiles.csv)

For network representation:
| Feature | C0 | C1 | C2 | C3 |
|---|---:|---:|---:|---:|
| Number of games | 408 | 59 | 32 | 316 |
| Targeted fragility (mean) | 0.196 | 0.259 | 0.143 | 0.139 |
| Network volatility (mean) | 0.200 | 0.247 | 0.173 | 0.168 |
| Active node fraction (mean) | 0.900 | 0.806 | 0.949 | 0.954 |
| LCC fraction (mean) | 0.974 | 0.957 | 0.962 | 0.985 |
| Max. piece betweenness (mean) | 0.369 | 0.400 | 0.324 | 0.323 |
| Max. piece PageRank (mean) | 0.059 | 0.078 | 0.049 | 0.048 |
| Max. square betweenness (max.) | 0.501 | 0.506 | 0.323 | 0.488 |
| Absolute shift in max. square betweenness (max.) | 0.408 | 0.404 | 0.185 | 0.412 |
| Defence edges (mean) | 28.21 | 19.94 | 35.58 | 36.20 |
| Attack-defence balance (mean) | -0.687 | -0.603 | -0.734 | -0.739 |
| Cross-midline ratio (mean) | 0.182 | 0.200 | 0.166 | 0.171 |

- **C0** - Not many outliers in terms of a specific feature, sort of intermediate component w/ moderate volatility, fragility, max. piece centrality etc.
- **C1** - Very volatile, and structurally fragile games, perhaps sharper and w/ greater concentration on specific areas (pieces) of the board. Fewer defensive edges, perhaps indicating quite double-edged.
- **C2**- Low fragility and volatility, notably v. low shift in max.square centrality
- **C3** - Lowest fragility, volatility, low cross-midline ratio etc. Most defence edges, and greater LCC fraction - perhaps indicating the most structurally stable games.

- Overall, the components seem to characterise games through structural stability, and distribution of node importance. This is different to the phase transitions and development most notable in the conventional representation.

[Network component profiles](output/results/gmm/network_component_profiles.csv)

For the combined representation:
| Feature | C0 | C1 | C2 |
|---|---:|---:|---:|
| Number of games | 190 | 485 | 140 |
| Game length (moves) | 53.05 | 42.52 | 31.26 |
| Opening length (moves) | 15.71 | 17.91 | 18.39 |
| Middlegame length (moves) | 5.58 | 13.26 | 10.29 |
| Endgame length (moves) | 31.76 | 11.34 | 2.58 |
| Symmetric castling | 34.7% | 100% | 44.4% |
| Material captured by White | 31.69 | 23.91 | 16.45 |
| Targeted fragility (mean) | 0.219 | 0.171 | 0.141 |
| Network volatility (mean) | 0.218 | 0.186 | 0.167 |
| Defence edges (mean) | 22.94 | 32.53 | 36.17 |

- **C0** - Most defensive edges and lowest network volatility, but shortest games. Seems to indicate the relatively stable short games that perhaps are clarified to a result very quickly
- **C1** - Most material captured, longest games. This seems to indicate the longer endgame that are substantially simplified early on.
- **C2** - Symmetric castling, and intermediate network metrics, perhaps these are the more conventional games which aren't heavily towards the endgame or the opening.

- Notably the combined representation captures the relationship between conventional and network measures that are both related to higher-level concepts of simplification and transitions to e.g. endgame.

[Combined component profiles](output/results/gmm/combined_component_profiles.csv)

### c. Evaluation

| Measure | Conventional | Network | Combined |
|---|---:|---:|---:|
| Silhouette score | 0.195 | 0.132 | 0.064 |
| Mean maximum membership probability | 99.34% | 91.96% | 99.86% |
| Uncertain assignments (p_max < 0.6) | 0.25% | 3.68% | 0.00% |
| Smallest cluster | 70 | 32 | 140 |
| Successful bootstrap iterations | 30/30 | 30/30 | 30/30 |
| Mean bootstrap ARI | 0.874 | 0.627 | 0.384 |
| 10th percentile bootstrap ARI | 0.810 | 0.443 | 0.121 |

- All the representations showed low silhouette scores, indicating a lot of overlap between components in the feature space.
- Conventional clustering showed greatest reproducibility under bootstrap ARI.
- Combined representation notably exhibited lower stabilities - perhaps due to e.g. greater model complexity/dimensionality, although this needs further investigation.
- All membership probabilities were very high, but this was not equivalent to well-defined clusters.

[Complete model evaluation results](output/results/gmm/gmm_best_models.csv)#

### d. Cross-Representation Comparisons

Agreement between clusters across the representations was evaluated using ARI.


| | Conventional | Network | Combined |
|---|---:|---:|---:|
| Conventional | 1.000 | 0.014 | 0.653 |
| Network | 0.014 | 1.000 | 0.123 |
| Combined | 0.653 | 0.123 | 1.000 |

- Very interestingly, conventional and network clustering showed almost no agreement.
- Combined representation resembled conventional clustering rather than network.
- This seems to strongly support the hypothesis that network representation produces a novel, distinct categorisation of games, not captured by conventional features. (Though this doesn't mean greater e.g. predictive utility, of course)

[Cross-representation ARI matrix](output/results/gmm/gmm_cross_representation_ari.csv)

## 3. Player Profiling

19 players had a min. of 40 games, for a total of 1170 player-game pairs.

[Player observation counts](output/results/players/player_counts.csv)

### a. Game-Cluster Profiles

<p align="center">
  <img src="output/results/players/cluster_profiles.png"
       width="100%">
</p>

<p align="center">
  <em>Figure 3. Mean GMM membership probabilities
  for each player's games, for each feature representation.</em>
</p>

- Conventional and combined representations both exhibited similar patterns w/ C1 the dominant component for every player
- For network features the main components were C0 and C3.

Looking at the individual network cluster profiles for some players:


| Player | C0 | C1 | C2 | C3 |
|---|---:|---:|---:|---:|
| Overall game dataset | 49.7% | 7.9% | 3.9% | 38.5% |
| Vachier-Lagrave | 48.4% | 17.8% | 0.0% | 33.8% |
| Caruana | 47.3% | 14.3% | 1.7% | 36.7% |
| Kramnik | 62.2% | 5.5% | 2.0% | 30.3% |
| Svidler | 44.9% | 2.6% | 17.7% | 34.8% |
| Adams | 41.6% | 3.7% | 3.4% | 51.3% |
| Tomashevsky | 32.7% | 6.7% | 0.0% | 60.7% |

- MVL and Caruana most strongly associated w/ C1 compared to others, which were characterised by the most fragile and volatile games.
- Conversely Adams and Tomashevsky were most stable and structurally connected (C3).
- This does seem to match w/ conventional ideas of Adams as a more positional player, whereas e.g. MVL highly tactical.
- Notably, at this stage both players in a given game were assigned the same membership probabilities so no w/b separation (subtly different question - what games did you tend to be in, vs how did you characterise the game)

### b. Individual Feature Profiles

<p align="center">
  <img src="output/results/players/game__player_profiles.png"
       width="100%">
</p>

<p align="center">
  <em>Figure 4. Mean colour-adjusted standardised
  conventional feature values for each eligible player.</em>
</p>

<p align="center">
  <img src="output/results/players/net__player_profiles.png"
       width="100%">
</p>

<p align="center">
  <em>Figure 5. Mean colour-adjusted standardised
  network feature values for each eligible player.
  Both heatmaps use a common colour scale.</em>
</p>

- Conventional profiles tended to show difference in terms of development, exchanging and space.
- Network profiles instead focussed on piece coordination, and distribution of influence/structural importance.

Notable examples:

| Player | Network Feature | Mean z-score |
|---|---|---:|
| Tomashevsky | Defence edges (mean) | +0.740 |
| Tomashevsky | Shared influence fraction (mean) | +0.600 |
| Tomashevsky | Attack-defence balance (mean) | -0.649 |
| Vachier-Lagrave | Attack-defence balance (std.) | +0.471 |
| Adams | Shared influence fraction (std.) | -0.479 |
| Carlsen | Cross-midline ratio (mean) | +0.378 |
| Svidler | Shared influence fraction (mean) | +0.382 |
| Kramnik | Cross-midline ratio (mean) | +0.382 |
| Anand | Max. piece betweenness (mean) | -0.440 |

- Tomashevsky seemed to have the most distinctive network profile, w/ larger defence edges, more overlapping influence, and seeming to play strategic, whole-board games.
- MVL showed greater variability in attack-defence balance, maybe indicating his fighting play; whilst Michael Adams played with notably less variability in shared influence.
- Carlsen and Kramnik had high cross-midline ratios, suggesting their play often involved both halves of the board (rather than more cramped maneuvering w/in your own half)
- These findings do corroborate roughly with human-observed notions of MVL as attacking, Tomashevsky and Adams as more positional players.
- Notably some of these network features, e.g. defence edges also overlaps w/ conventional features of less material exchanges, so whether these key characteristics of play are something new that network features offer, or alternative descriptions of conventional features requires further exploration.

- Importantly, many of these deviations were very small, with no dinstinctive player characteristic more than one standard deviation from dataset average.
- This may be due to a relatively limited number of features and a small dataset, but would need further investigation and analysis.

[Player feature profiles](output/supporting/players/player_feature_profiles.csv)

## 4. Player Classification

Five-fold cross-validation grouping by tournament, was used to evaluate ability of each feature representation to distinguish players in a previously unseen tournament.

<p align="center">
  <img src="output/results/classification/classification_comparison.png"
       width="80%">
</p>

<p align="center">
  <em>Figure 6. Balanced accuracy of logistic regression and random forest classifiers for each feature representation, compared w/ the dummy baseline and uniform chance-level performance.</em>
</p>

| Representation | Classifier | Balanced Accuracy | Macro F1 |
|---|---|---:|---:|
| Conventional | Logistic regression | 9.61% | 0.0761 |
| Conventional | Random forest | 9.45% | 0.0871 |
| Network | Logistic regression | 9.72% | 0.0859 |
| Network | Random forest | 8.75% | 0.0833 |
| Combined | Logistic regression | 9.18% | 0.0822 |
| Combined | Random forest | 9.53% | 0.0857 |
| Baseline | Dummy classifier | 5.26% | 0.0089 |

- Both logistic regression and RF for all representations exceeded the dummy baseline.
- Best-performing classifier in terms of accuracy was logistic regression w/ network features (roughly 1.85x chance-level)
- The performance was, however, only marginally better for logistic regression, and network features were worse w/ RF.
- Combining network and conventional featured show no clear imporvement in performance.

- However, all performances were relatively low across all models, suggesting features were still insufficient for player identification models
- This was perhaps due to similar playing strength and increasing universality of chess style, along with a small dataset.
- Additionally features were aggregated across an entire game (w/ only e.g. mean, max.) losing potential valuable information (a further step could be to approach each phase - opening/middlegame/endgame individually)
- This may ultimately also indicate the use of network features as a descriptive tool rather than a predictive one.

[Full classification results](output/results/classification/classification_results.csv)
[Out-of-fold predictions](output/supporting/classification/out_of_fold_predictions.csv)

## 5. Preliminary Conclusions

- The most interesting observation is perhaps the lack of clustering agreement between conventional and network features, as well as many network features showing a very low Spearman correlation to conventional.
- However, a lot of overlap was still observed, this may be due to poor choice of features, but also because many features are trying to describe similar high-level chess concepts, which are often related
- The descriptive potential of network features is interesting, as many of the initial observations about specific player profiles are similar to traditional views of players as strategic/attacking.
- Additionally, whilst there was a marginal improvement above chance for the prediction models this was not significant; although the dataset was small and information was lost e.g. standardising the features, it may also be further affirmation that deep learning models might just be a lot more suited to this sort of player identification.
