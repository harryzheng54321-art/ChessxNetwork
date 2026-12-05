# Methodology

## Research Pipeline

```mermaid
flowchart TD
    A[PGN dataset] --> B[Data preprocessing]
    B --> C[Piece-square networks]
    A --> D[Conventional features]
    C --> E[Network features]
    D --> F[Data merging]
    E --> F
    F --> G[Game dataset]
    F --> H[Player dataset]
    G --> I[Exploratory analysis and GMM]
    H --> J[Player profiling and classification]
```

## 1. Data Sourcing

- Games were sourced from [PGN Mentor tournament archive](https://www.pgnmentor.com/files.html#events) [1], in a PGN format.
- For a starting exploratory dataset, selected 815 games, exclusively from elite tournaments, starting from 2016 Tata Steel Master to the 2017 Sinquefield Cup
- Tiebreaker blitz games were removed, to ensure that all games remained at a classical time controls (as a control variable in preliminary analysis)
- Player names often were under various abbreviations - were homogenised manually for consistent identification across tournaments
- Raw pgn games stored in `data/raw/2016-17_classical.pgn`

## 2. Data Preprocessing

- For conventional features, no intermediate representation was needed, features were extracted directly from the raw PGNs.
- For network features, the dataset parsed using python-chess library, position was extracted at every ply (half-move).
- Along w/ game_id, ply, fen, game_result, each position was abstracted into a piece-square graph, with pieces and squares as nodes (all 64 squares were nodes).
- A custom-built piece_influence function determined which squares each piece had an edge to, stored in Parquet format for later feature extraction.

## 3. Network Representation

- Pieces were determined to have influence if they directly 'attacked' a square.
- Pieces were also given an edge to the square they occupied.
- The first special case were 'long-range batteries' of e.g. rook/rook, rook/queen, or bishop/queen.
- Another special case was bishop/pawn or queen/pawn, where a 'short-range battery' was formed.
- These special cases are perhaps best imagined as what would happen if there were multiple exchanges on a given square, and whether a piece could be involved in those exchanges - therefore capturing this idea of influence more completely than relying solely on e.g. legal moves, or python-chess board.attack() which includes squares occupied by pieces but nothing beyond that.

<p align="center">
  <img src="assets/normal.png" width="30%">
  <img src="assets/long-range_battery.png" width="30%">
  <img src="assets/short-range_battery.png" width="30%">
</p>

<p align="center">
  <em>Figure 1. Comparison of standard influence (left), a rook's 'long-range battery' (middle), and a bishop's 'short-range battery' (right). All highlighted squares have edges w/ piece in yellow. Positions constructed and annotated using Lichess.</em>
</p>

- An edge that was formed due to source piece occuping the square was labelled 'occupied_by'.
- All other edges were labelled 'influence', and split further into special cases of 'attack' (where the target square had an oppositely-coloured piece occuping it), and 'defense' (where the target square was occupied by a piece of the same colour). Other influence edges were 'empty_square'
- For majority of the analysis, the graph was therefore directed (influence edges piece -> square; occupation edges square -> piece).

<p align="center">
  <img src="assets/position_graph.png" width=45%>
  <img src="assets/position_db.png" width=45%>
 </p>

 <p align="center">
  <em>Figure 2. Graph representation (left) and original chess position (right) of ply 45 of the game Bouska-Zheng. Graph visualisation using Gephi, chess game reproduction using Chessbase16.</em>
</p>

## Feature Extraction

Two sets of features were used, conventional and network, to determine whether network features could offer something that conventional featuers (i.e. more commonly and traditionally used in science of chess research) couldn't.

### Conventional Features
This feature set was adapted from the non-engine-based methods proposed by Mehdiyev (2025) [2]. This was primarily done for simplicity at the exploratory stage, and a clear next step would be to include engine-based features as well (e.g. blunder move counts, measures of evaluation changes over a game).

The features were split into 3 main categories:
1. **Game Structure**

| Feature | Calculation | Motivation |
|---|---|---|
| `n_moves` | Total n(plies) / 2 | Game length |
| `n_op` | n(opening plies) / 2 | Opening length |
| `n_mid` | n(middlegame plies) / 2 | Middlegame length |
| `n_end` | n(endgame plies) / 2 | Endgame length |
| `m_dev_w/b` | Move number when all 4 minor pieces have moved | Development speed |
| `Q_dev_move_w/b` | Move number of queen's first move | Queen involvement in a game |
| `Q_life_moves_w/b` | n(plies) until queen is captured (excluding promotion) / 2; otherwise duration of the game if not captured | Queen simplification |
| `C_move_num_w/b` | Move number when castles | King safety |
| `C_type` | Same-side, opposite-side/single side or no castling | Castling as a proxy for imbalance in the position |

- Opening was defined heuristically to end when both sides' kings moved (i.e. castled or lost the right to castle), and rooks became connected. The maximum opening length was capped at 40 plies.
- Endgames were defined to begin when the remaining total piece value (using standard piece values - see 2. Material Dynamics) was less than 26 or the queens were both exchanged off.
- Middlegames were defined to be anything that was neither an openning or an endgame.
- These 'phases' during the games were non-overlapping, such that the transition to an endgame would take precedence over other phases.
- All ply values were taken as absolute values rather than proportions of the total game, as game length is considered a character of the game, rather than something that should necessarily be controlled for.
- Where the feature is _w/b, separate features were extracted for the white and the black side of the game.

2. **Material Dynamics**

- Standard piece values were assigned, with the king not considered.
  
| Piece | Value |
|---|---:|
| Pawn | 1 |
| Knight | 3 |
| Bishop | 3 |
| Rook | 5 |
| Queen | 9 |
| King | 0 |

| Feature | Calculation | Motivation |
|---|---|---|
| `M_chg_w/b` | Total material value captured by each side | Extent of material won (measure of exchanges) |
| `M_std` | Standard deviation of White's material value minus Black's material value across all positions | Variability of material imbalance |

- The 'material change' therefore represented the extent of material won, and so looked to capture a sense of the typical extent of simplifications.
- The standard deviation instead measured the distribution of the net material imbalance over a game.

3. **Positional Features**

This is perhaps most similar to some of the network features, as it tries to capture a more subtle strategic and spatial aspect to the game.

| Feature | Calculation | Motivation |
|---|---|---|
| `Mob_avg_w/b` | Mean n(legal moves) / player's remaining piece count | Piece activity |
| `P_chg_w/b` | Proportion of pawn moves made by a side | Pawn activity |
| `P_ctrl_w/b` | Mean n(squares) attacked by pawns | Pawn structures |
| `C_ctrl_w/b` | Mean n(central squares) occupied or attacked by a player's pieces | Central control |
| `S_adv_w/b` | Mean n(squares in the opponent's half) occupied or attacked by the player's pieces | Positional space |

- Central squares were defined to by e4, d4, e5 and d5.
- A square that was attacked multiple times was considered to only be attacked once, though adding weighting may be something that could be investigated further.
- 'Attack' here refers to a standard definition rather than the custom-built influence in the network case (i.e. squares which would be legal moves).

### Network Features

Features were chosen to capture a range of methods of characterising a chess game through a network theoretical lens. These were split into 3 main categories.

1. **Topology**

Hoped to describe the overall organisation of a given network/position in a game in terms of its connectivity and volatility.

| Feature | Calculation | Motivation |
|---|---|---|
| `influence_density` | n(influence edges) / n(possible piece-square pairs) | Measure of extent of influence |
| `influence_entropy` | Normalised Shannon entropy of piece influence degrees | Distribution of influence among pieces |
| `avg_path_length` | Mean shortest-path distance within the largest connected component (LCC) | Measure of average structure separation |
| `diameter` | Max. shortest-path distance w/in the LCC | Max. structural separation |
| `lcc_fraction` | Number of nodes in the LCC / n(active nodes) | How fragmented the network is |
| `active_node_fraction` | Number of active nodes / the original number of nodes | Network participation |
| `global_efficiency` | Mean reciprocal shortest-path distance across all active node pairs | Connectedness of the network |
| `targeted_fragility` | Relative efficiency loss following targeted node removal | Dependence on structurally important nodes |
| `network_volatility` | Jaccard distance between consecutive network edge sets | Extent of structural change between positions |

##### Influence Density

Influence density is defined as:

$$
\rho_I = \frac{|E_I|}{64N_P}
$$

where $E_I$ is the set of influence edges and $N_P$ is the number of remaining pieces.

- By excluding 'occupied_by' edges, this normalisation of graph density tries to consider the theoretical number of piece-square edges, compared to the given number of edges.

##### Influence Entropy

The proportion of total influence for a given piece $i$ was defined as:

$$
p_i = \frac{d_i}{\sum_j d_j}
$$

where $d_i$ is the outgoing influence degree of piece $i$.

Normalised Shannon entropy is then calculated as:

$$
H_I = -\frac{\sum_i p_i\log_2(p_i)}{\log_2(N_P)}
$$

- Higher entropy would indicate a more even distribution of influence amongst pieces, whilst lower entropy indicates that influence is concentrated among particular pieces.
- Pieces with zero influence were included in the normalisation, but excluded from the logarithmic calculation. 

##### Shortest Paths and Connectivity

- Shortest paths were calculated with the Floyd–Warshall algorithm (on an active, undirected graph).
- Path length represents the number of graph edges, taken to all be unweighted.
- Average path length and diameter were restricted to the largest connected component (to avoid infinite distances between disconnected nodes).
- The LCC fraction and active node fraction were calculated separately to give an idea towards network fragmentation and the number of isolated nodes (i.e. squares which have no received influence)

##### Fragility

The concept of fragility was inspired by Barthelemy (2025) [3]. However, implementation here used global efficiency [4] rather than the sum of betweenness centrality of pieces, measuring its relative reduction when you remove a highly important node, as is done in established vulnerability methods [5].

Global efficiency was defined as:

$$
E(G) = \frac{1}{N(N-1)}
\sum_{i \neq j}\frac{1}{l_{ij}}
$$

where $N$ is the number of active nodes and $l_{ij}$ is the
shortest-path distance between nodes $i$ and $j$.

- Global efficiency considered all active nodes, with disconnected node pairs assigned zero.
- Shorter paths contribute more strongly to global efficiency.

The node with the highest betweenness centrality was removed from the active graph and global efficiency was recalculated.

$$
F = \frac{E_{\text{original}}-E_{\text{removed}}}
{E_{\text{original}}}
$$

- The original number of nodes was always used in the efficiency denominator, so efficiency would be compared with the same original set of node pairs.
- Fragility therefore was a measure of the robustness of the network structure


##### Network Volatility

Network volatility was defined as the Jaccard distance between edge sets of consecutive positions:

$$
V_t = 1-\frac{|E_t\cap E_{t-1}|}{|E_t\cup E_{t-1}|}
$$

- Edges were distinguished by various attributes (source/target; type - occupation/influence; relation - attack/defense/empty square). All edge types were included.
- Zero meant identical edge sets, whilst one meant no shared edge.
- The metric captured piece movement, and rapidity of changes w/in a position (dynamic vs static game).

2. **Centrality**

Measures of centrality investigate the structural importance of specific pieces or squares for a position/network. Betweenness centrality and PageRank were used, in an attempt to complement each other with shortest-path-pased and connectivity-based interpretations.

##### Betweenness Centrality

For an undirected graph containing $N$ nodes:

```math
C_B(v) = \frac{2}{(N-1)(N-2)}
\sum_{\substack{s\lt t\\s,t\neq v}}
\frac{\sigma_{st}(v)}{\sigma_{st}}
```

where $\sigma_{st}$ is the number of shortest paths between nodes $s$ and $t$, and $\sigma_{st}(v)$ is the number passing through node $v$. Disconnected pairs contribute zero.

- Therefore identifies 'structural intermediaries' in a position.

##### PageRank

PageRank assigns importance according to the probability of visiting a node during a random walk.

$$
PR(v) = \frac{1-\alpha}{N}
+\alpha\sum_{u\sim v}\frac{PR(u)}{\deg(u)}
$$

A standard damping factor of $\alpha=0.85$ was used.

These centrality measures were then used to extract the following features:

| Feature | Calculation |
|---|---|
| `max_betweenness_piece` | Max. betweenness among piece nodes |
| `std_betweenness_piece` | Standard deviation of piece betweenness |
| `max_betweenness_square` | Max. betweenness among square nodes |
| `std_betweenness_square` | Standard deviation of square betweenness |
| `max_pagerank_piece` | Max. PageRank among piece nodes |
| `std_pagerank_piece` | Standard deviation of piece PageRank |
| `max_pagerank_square` | Max. PageRank among square nodes |
| `std_pagerank_square` | Standard deviation of square PageRank |

- These were calculated on the full active graph and then separated into piece/square nodes
- The max. values captured the greatest individual centrality, so the most important piece/square in a position; whilst the standard deviation captures the extent to which centrality varies among nodes of the same type, i.e. how concentrated influence was amongst certain pieces or squares (e.g. high tension around certain squares).

3. **Interactions**

Interaction features looked at a different aspect of the network - which was the interplay between the white and black sides of a chess game.

| Feature | Calculation | Motivation |
|---|---|---|
| `attack_edges` | n('attack' influence edges) | Piece-piece tension in a positon |
| `defense_edges` | n('defend influence edges) | Extent of defensive play w/in a position |
| `attack_defense_balance` | Difference between attack and defence counts, normalised by their sum | Relative attacking or defensive emphasis |
| `cross_midline_edges` | n(influence edges connecting opposite halves of the board) | Extent of influence in opponent's half |
| `cross_midline_ratio` | Proportion of influence edges crossing the board's midpoint | Relative attacking/defending spatial interaction |

- As a reminder, 'attack' influence edges referred to the edge leading to a target square occupied by an opponent's piece, and 'defense' was occupied by a piece of the same colour
Attack-defence balance was defined as:

$$
B_{AD} = \frac{A-D}{A+D}
$$

where $A$ and $D$ represent the number of attack and defence edges, respectively.

- The metric ranges from -1 to 1: positive values meaning a greater number of attack edges and negative values indicating a greater number of defence edges.
- (So undefined when no attack/defence edges exist)
- The board was considered split along the 4th/5th rank. Cross-midline edges could travel into/from opponent's half, i.e. did not necessarily represent forward/attacking moves.

4. **Temporal Shifts**

Given a game is a dynamic network of graphs, temporal shifts could also be considered.

For a metric $x$ at position $t$, the signed shift is:

$$
\Delta x_t = x_t-x_{t-1}
$$

The corresponding absolute shift is:

$$
|\Delta x_t| = |x_t-x_{t-1}|
$$

Both signed and absolute shifts were calculated for:

a. Maximum piece betweenness
b. Maximum square betweenness
c. Maximum piece PageRank
d. Maximum square PageRank
e. Attack-defence balance
f. Cross-midline ratio

- Signed shifts captured the direction of change, whereas absolute shifts capture its magnitude.
- Centrality shifts describe changes in the max. centrality value, rather than a particular piece or square throughout a game.
- Temporal comparisons were restricted to consecutive positions within the same game.

### Player-Specific Features

A subset of the features mentioned were also used to characterise individual sides white/black (rather than the game as a whole).

- For conventional features, as already mentioned, the 10 features calculated separately for White and Black were used.
- For network features, the following metrics were calculated for white and black:

| Category | Features |
|---|---|
| Topology | Influence density, influence entropy |
| Centrality | Max. and standard deviation of piece betweenness and PageRank |
| Interactions | Attack edges, defence edges, attack-defence balance, cross-midline ratio |
| Coordination | Shared influence fraction |

- Features were extracted from the position immediately before each player's move, as with the conventional positional features.
- For density, entropy and interaction features, only edges from a player's own pieces were considered.
- For centrality, calculations were still carried out on the full active graph, but only centrality values of a player's own pieces were explored.
- Other features (e.g. efficiency, diameter and fragility) were not included, as they better describe characteristics of a whole position rather than an individual side.

##### Shared Influence Fraction

A final player-specific feature was introduced to capture a sense of coordination between a player's pieces.

```math
S_I = \frac{\left\lvert\{s:c_s\geq2\}\right\rvert}
{\left\lvert\{s:c_s\geq1\}\right\rvert}
```

where $c_s$ is the number of the player's pieces influencing square $s$.

- This therefore represents the proportion of influenced squares which are influenced by more than one of the player's pieces.
- Higher values would suggest a greater degree of overlapping influence, potentially indicating piece coordination.

## Data Merging

Two separate datasets were created from the features extracted, a game-level 'master' dataset (looking at games as a whole), and a player-level dataset (looking at the white/black side specifically). There was some overlap, but in the player_level dataset features were specifically separate for each colour

1. Game-level dataset

- Overall, 26 conventional features were taken (incl. separate w/b for some). These were already taken from a game level.
- The 34 network features were calcualted for each position, and theerfore had to be aggregated using a mixture of mean, std. and max. where appropriate for each feature, as below.

| Feature | Aggregation | 
|---|---|
| General topology | Mean, std. | 
| Network volatility | Mean, std., max. |
| Maximum centrality | Mean, max. |
| Centrality std. | Mean, std. |
| Interaction edge counts | Mean, max. |
| Interaction ratios/balances | Mean, std. |
| Signed temporal shifts | Mean, std. |
| Absolute temporal shifts | Mean, max. |

- All positions incl. starting and final position were taken into account
- Post-aggregation, there were 69 overall game-level network features, leading to 95 features overall per game_id in master_dataset.csv.

2. Player-level dataset

- For evry game, there were two rows in the dataset, one for white, one for black
- 10 conventional features were separated for w/b
- The 11 player-sepcific network features were aggregated w/ mean and standard deviation to get a sense of location/distribution of metrics - leading to 22 player-specifc network features
- Each feature was considered before a given person's moves, i.e. white when it is white to move, not after white's move.
- These were stored in player_dataset.csv

N.B.
- Features which measured the move at which an event occurred (e.g. developing all minor pieces) were additionally encoded w/ a binary feature 1 if occurred, 0 if didn't occur.
- The move assigned to an event which didn't occur was ceil(n_moves)+1 i.e. beyond the end of a game


## Analytical Methodology

```mermaid
flowchart TD
    A[Game-Level Dataset] --> C[Game Feature Representations]
    B[Player-Level Dataset] --> D[Player Feature Representations]

    C --> E[Exploratory]
    E --> E1[Spearman Correlation]
    E --> E2[PCA Visualisation]
    E --> E3[Ridge Regression]

    C --> F[GMM]
    F --> F1[BIC Model Selection]

    F1 --> F2[Cluster Evaluation]
    F1 --> F3[Game Component Profiles]
    F1 --> F4[Cross-Representation ARI]
    F1 --> F5[Game Membership Probabilities]

    B --> G1[Player Game-Cluster Profiles]
    F5 --> G1

    D --> G2[Player Feature Profiles]
    D --> H1[Logistic Regression]
    D --> H2[Random Forest]
    H1 --> I[Classification Evaluation]
    H2 --> I
```
- For comparison (to test the overall hypothesis), 3 feature representations were used: conventional, network, and combined (conventional + network).
- Before analysis, generally, remaining missing values were median imputed, constant features (0 variance) removed.
- Features were standardised to have mean of 0 and a standard deviation of 1 (given the various scales used in terms of absolute values etc.)

$$
z_{ij}=\frac{x_{ij}-\mu_j}{\sigma_j}
$$

### 1. Exploratory Analysis
Conventional and network features were compared at a game level.

a. **Spearman Correlation**
Spearman's rank correlation coefficient calculated between all conventional-network feature pairs.

$$
\rho_s=\mathrm{corr}(R(X),R(Y))
$$

where $R(X)$ and $R(Y)$ represent the ranks of the observations of the respective features.
- Spearman was used rather than Pearson correlation as relationships were unkown and shouldn't be assumed linear
- Correlations calculated notably w/out median imputation.
- A complete cross-correlation matrix was retained for further in-depth exploration.

It provided an initial idea of which network features were similar in their role to existing conventional metrics

b. **Principal Comoponent Analysis (PCA)**
PCA performed on each feature representation separately. Each principal component represented a linear combination of the original feautres.

$$
PC_k=\sum_{j=1}^{p}a_{kj}z_j
$$

- So first principal component captures max. variance, then other components capture greatest remaining variance subject to orthogonality.
- First two principal components visualised together, giving sense of distribution of games w/in feature space.
- Explained variance rations and principal component coefficients were retained.

c. **Ridge Regression**
Investigated redeundancy of network feeatures, by seeing extent to which network features could be predicted from conventional features.

Minimises the following objective function:

$$
\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
+\alpha\sum_{j=1}^{p}\beta_j^2
$$

- The additional regularisation term was helpful given the linear dependencies amongst conventional features (e.g. several features related to development)
- Regularisation parameter of $\alpha=10$ was used somewhat arbitrarily.
- Features had to have a min. of 20 observations and some nonzero variation.

Predictability was evaluated w/ coefficient of determination calculated using out-of-fold (OOF) predictions.

$$
R^2=1-\frac{\sum_i(y_i-\hat{y}_i)^2}
{\sum_i(y_i-\bar{y})^2}
$$

- Higher $R^2$ was an indicator of feature redundancy, whilst low $R^2$ suggested it was something conventional features couldn't capture.
- $R^2$ did not necessarrily imply features were meaningful, as it could also come from various noise etc., simply means that variation couldn't be found by some chosen linear model.

- Shuffled five-fold cross-validation was to check consistency of model.

### 2. Gaussian Mixture Models (GMM)
Unsupervised clustering was used to determine whether games could be characterised meaningfully by given feature representation.

- Prior to clustering, PCA was applied for dimensionality reduction, whilst retaining at least 90% of total variance to not lose potentially useful information.
GMM measures overall distribution of observations as a weighted combination of Gaussian distributions:

$$
p(\mathbf{x})=\sum_{k=1}^{K}\pi_k
\mathcal{N}(\mathbf{x}\mid\boldsymbol{\mu}_k,\boldsymbol{\Sigma}_k)
$$

where:
- $K$ represents the number of components.
- $\pi_k$ represents the mixing weight of component $k$.
- $\boldsymbol{\mu}_k$ represents its mean vector.
- $\boldsymbol{\Sigma}_k$ represents its covariance matrix.

GMMs were chosen, compared to e.g. K-Means, due to ability to provide probabilistic rather than discrete cluster assignments; since chess games are often long and complex, so might not necessarily exhibit characteristics associated solely w/ one category.

a. **Model Selection**
- For every feature representation, models containing 1-10 inclusive components were considered, alongside covariance structures of full, diagonal and tied.
- Five initialisations were considered for each configuration, and a max. of 500 iterations per initialisation (arbitrarily)
- Converged model w/ lowest Bayesian Information Criterion (BIC) selected for each representation as 'best model'

$$
\mathrm{BIC}=-2\ln(\hat{L})+q\ln(n)
$$

where $\hat{L}$ represents the maximised likelihood, $q$ the number of model parameters and $n$ the number of observations.

BIC was used as it provided a balance between fit and model complexity, so e.g. wouldn't favour models w/ lots and lots of components (less useful for clustering some simpler proxy of 'style').

b. **Component Profiles**
To then interpret the GMM components, a weighted mean of original features were calculated (respective membership probabilities of games as weights)

$$
\bar{x}_{kj}=
\frac{\sum_i p_{ik}x_{ij}}
{\sum_i p_{ik}}
$$

where $p_{ik}$ represents the membership probability of game $i$ in component $k$.

- Observations with missing values for the respective feature were excluded from both sums.
- Component profiles allowed princpal components to be interpreted back interoms of original chess/network characteristics.

c. **Evaluation**
To evaluate clusters, several measures were used:

| Measure | Motivation |
|---|---|
| Silhouette score | Separation of clusters |
| Maximum membership probability | Confidence of component assignments. |
| Smallest cluster size | Identify overly small groupings |
| Bootstrap stability | Assess sensitivity to changes in the sample of games |

- For bootsrapping, 30 samples were generated randomly (w/ replacement); w/ component count and covariance structure retained from selected model.
- PCA and GMM repeated for each and cluster assignments for out-of-bag observations compared w/ assignments of original model.
- Agreements between cluster assignments measured w/ Adjusted Rand Index (ARI).

d. **Cross-Representation Comparison**
ARI also used to compare cluster assignments for each feature representation (conventional, network combined).

Differences between clusterings were considered, as well as stability, separation, component profiles etc.; as low agreement (again) is not equaivalent to additional utility of network features.

### 3. Player Profiling
More descriptive analysis, two approaches were used to investigate playing 'style'. For both, players had to have at least 40 games from the dataset to be eligible for profiling.

a. **Game-cluster Profiles**
GMM membership probabilities were used, merged w/ player-level dataset (using game_id). The mean membership probability for each component was calcualted across a player's games:
$$
P_{ik}=\frac{1}{n_i}\sum_{g\in G_i}p_{gk}
$$

where $G_i$ represents the set of games played by player $i$, and $n_i$ represents the number of these games.

- The resulting profiles were visualised using stacked bar charts for each feature representation.
- An important distinction to make is that both players in a game were given same membership probabilities, so the profiles were indicators of what types of games a player tended to be in, rather than their individual contribution to the charateristifcs of the game (i.e. a solid player against an attacking player might be influenced to a different style)

b. **Individual Feature Profiles**
Features were standardised separately for w/b:

$$
z_{ij}=\frac{x_{ij}-\mu_{cj}}{\sigma_{cj}}
$$

where $\mu_{cj}$ and $\sigma_{cj}$ represent the mean and standard deviation of feature $j$ across observations of colour $c$.

Individual feature profiles therefore also aimed to account for differences in a player as White and the same player as Black (from White having first move, systematic difference intrinsic to chess).

- Mean standardised feature values then calculated for all eligible players using all available observations (i.e. filtered out ineligibile player afterwards).
- And then conventional/network player profiles visualised separately on heatmpas w/ common colour scale.

Individual feature profiles allowed for differences in player 'style' to be investigated, and whether the same differences were exhibited using network vs conventional characteristics.

### 4. Player Classification

Supervised classification, that tried to investigate whether characteristics were actually sufficient to distinguish players from unseen games.
- An observation represented a given player's side of the game, w/ the player identity as the target variable
- The min. games to be considered was 40 games in the dataset (either w or b)

a. **Classification Models**
Two classifiers were tested:
- *Logistic Regression*: If style could be seen from a linear combination of features. Regression implemented w/ L2 regularisation and $C=1$.
- *Random Forest*: Instead using nonlinear interactions between features, using 300 decision trees and min. leaf size of 3.

- Both models used class weighting to account for differences in observations between players.
- And both models applied to all 3 feature representations

b. **Cross-Validation**
Stratified grouped cross-valuation evaluated classification models' performances.
- Grouped by tournament (since e.g. form, similar conditions etc.), so generalisation to unseen tournaments were investigated.
- (If tournament grouping not possible, used game_id.)
- Observations from training and test sets could not be repeated; and every eligible player (min.40 games) used in each training set to ensure a player previously unseen wouldn't turn up in testing.
- Up to five folds were considred, w/ identical splits for all classifiers and feeature representations so they could be properly compared.

Performance was evaluted using balanced accuracy and macro F1-score, calculated from pooled OOF predictions.
Balanced accuracy represents the mean recall across all players:

$$
BA=\frac{1}{K}\sum_{k=1}^{K}
\frac{TP_k}{TP_k+FN_k}
$$

Macro F1-score represents the mean F1-score across all players:

$$
F1_{\mathrm{macro}}=\frac{1}{K}\sum_{k=1}^{K}
\frac{2TP_k}{2TP_k+FP_k+FN_k}
$$

- These measures were chosen to give equal importance to every player, whatever the number of observations (though this may be a methodological point worth further considering)/
- Performance was compared against a 'dummy baseline' model which always picked the player w/ the most observations in each training fold.

Overall, classification tried to give a quantitative idea of extent to which network features might capture player information (did not e.g. evaluate validity of GMM components - as separate supervised ML model used).


## References

[1] PGN Mentor (n.d.). *Download PGN Files — Events*.
https://www.pgnmentor.com/files.html#events

[2] Mehdiyev, S. (2025). *Data-Driven Chess Typology: A Computational
Approach — Machine Learning Classification of Player Types Based on
Game Data*. Master's thesis, Uppsala University.
https://urn.kb.se/resolve?urn=urn:nbn:se:uu:diva-562017

[3] Barthélemy, M. (2025). *Fragility of chess positions:
Measure, universality, and tipping points*.
Physical Review E, 111, 014314.
https://doi.org/10.1103/PhysRevE.111.014314

[4] Latora, V. and Marchiori, M. (2001).
*Efficient Behavior of Small-World Networks*.
Physical Review Letters, 87, 198701.
https://doi.org/10.1103/PhysRevLett.87.198701

[5] Latora, V. and Marchiori, M. (2005).
*Vulnerability and protection of infrastructure networks*.
Physical Review E, 71, 015103(R).
https://doi.org/10.1103/PhysRevE.71.015103
