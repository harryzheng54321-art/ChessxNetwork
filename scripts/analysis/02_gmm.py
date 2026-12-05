import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import make_pipeline
from analysis_utils import load_games, game_features, preprocess, analysis_dirs, SEED

# settings - arbitrary exploring
K_RANGE = range(1, 11)
COVARIANCES = ['full', 'diag', 'tied']
PCA_VARIANCE = .90
N_BOOTSTRAPS = 30


def transform():
    return make_pipeline(preprocess(), PCA(n_components=PCA_VARIANCE, svd_solver='full'))
    # uses PCA


def mixture(k, covariance, seed, n_init=5):
    return GaussianMixture(n_components=k, covariance_type=covariance,
                           n_init=n_init, max_iter=500, reg_covar=1e-5,
                           random_state=seed)


def main():

    out, support = analysis_dirs('gmm')

    df = load_games()
    sets = game_features(df)

    assignments = df[['game_id']].copy()
    probabilities = df[['game_id']].copy()

    best_results = []

    rng = np.random.default_rng(SEED) # for bootstrapping

    for name, X in sets.items():

        prep = transform()
        Z = prep.fit_transform(X)

        best = None

        # testing all covariance type and component counts
        for cov in COVARIANCES:

            for k in K_RANGE:

                if k > len(Z):
                    continue

                model = mixture(k, cov, SEED).fit(Z)

                # to determine preferred GMM
                bic = model.bic(Z)

                if model.converged_ and (best is None or bic < best[0]):
                    best = (bic, model)

        if best is None:
            raise RuntimeError(f'No converged GMM for {name}')
        # requires model to converge before it can be selected
        
        bic, model = best

        # evaluating model
        labels = model.predict(Z)
        p = model.predict_proba(Z)

        n_labels = len(np.unique(labels))

        # Model characteristics
        row = dict(feature_set=name, covariance=model.covariance_type,
                   k=model.n_components, bic=bic, aic=model.aic(Z), # AIC also recorded in case later prefer AIC
                   silhouette=silhouette_score(Z, labels) if 1 < n_labels < len(Z) else np.nan,
                   converged=model.converged_, dimensions=Z.shape[1],
                   smallest_cluster=np.bincount(labels, minlength=model.n_components).min())
        
        # ========================
        # Interpreting clusters
        assignments[name] = labels

        for k in range(model.n_components):
            probabilities[f'{name}__p{k}'] = p[:, k]
            # stores results for each representation

        means = []

        for k in range(model.n_components):
            # Returns from PCA space into a weighted component mean
            weights = pd.Series(p[:, k], index=X.index)
            means.append(X.mul(weights, axis=0).sum() / X.notna().mul(weights, axis=0).sum())

        
        profiles = pd.DataFrame(means).rename_axis('component')
        profiles.insert(0, 'n_games_hard', np.bincount(labels, minlength=model.n_components))
        profiles.insert(1, 'posterior_mass', p.sum(axis=0))
        profiles.to_csv(out / f'{name}_component_profiles.csv')

        # =============================
        # Bootstrapping
        scores = []

        for b in range(N_BOOTSTRAPS):

            idx = rng.integers(0, len(X), len(X))
            oob = np.setdiff1d(np.arange(len(X)), np.unique(idx))

            if len(oob) < 2:
                continue

            bootstrap_prep = transform()
            train = bootstrap_prep.fit_transform(X.iloc[idx])
            boot = mixture(model.n_components, model.covariance_type, SEED+b, n_init=3).fit(train)

            if not boot.converged_:
                continue

            # Predicting out-of-bag games
            pred = boot.predict(bootstrap_prep.transform(X.iloc[oob]))

            ari = adjusted_rand_score(labels[oob], pred) # Adjusted Rand Index
            scores.append(ari)

        # Summarising results
        best_results.append({**row, 'mean_max_probability': p.max(axis=1).mean(),
                             'fraction_uncertain': (p.max(axis=1) < .60).mean(),
                             'bootstrap_successes': len(scores),
                             'bootstrap_ari_mean': np.mean(scores) if scores else np.nan,
                             'bootstrap_ari_p10': np.quantile(scores, .1) if scores else np.nan})
        
        print(name, 'K=', model.n_components, 'covariance=', model.covariance_type)

    pd.DataFrame(best_results).to_csv(out / 'gmm_best_models.csv', index=False)

    probabilities.to_csv(support / 'gmm_cluster_probabilities.csv', index=False)
    names = list(sets)

    ari = pd.DataFrame([[adjusted_rand_score(assignments[a], assignments[b]) for b in names]
                        for a in names], index=names, columns=names) # 3x3 ARI matrix
    ari.to_csv(out / 'gmm_cross_representation_ari.csv')

    print(f'Main results: {out}\nSupporting data: {support}')


if __name__ == '__main__':
    main()
