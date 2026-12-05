import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from analysis_utils import load_games, game_features, preprocess, analysis_dirs, SEED


def main():

    out, support = analysis_dirs('exploratory')
    df = load_games()
    sets = game_features(df)
    X = sets['combined']

    # ============================
    # Spearman correlation, calculated pairwise w/out impuation 
    corr = X.corr(method='spearman')
    cross = corr.loc[sets['game'].columns, sets['network'].columns]
    cross.to_csv(support / 'spearman_cross.csv')

    # Plot 25 network features most correlated with conventional features for visualisation
    top = cross.abs().max().nlargest(25).index

    plt.figure(figsize=(16, 10))
    sns.heatmap(cross[top], cmap='vlag', center=0, vmin=-1, vmax=1)
    plt.title('Spearman correlation: 25 network features with strongest cross-set associations')
    plt.tight_layout()
    plt.savefig(out / 'cross_correlation.png', dpi=180)
    plt.close()

    # ===========================
    # PCA
    loadings = []

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    for ax, (name, features) in zip(axes, sets.items()):
        # for each of conventional, network and combined separately

        clean = features.loc[:, features.nunique() > 1]
        # removes columns w/ fewer than 2 distinct values

        z = preprocess().fit_transform(clean)
        # from analysis_utils.py (median imputation, removal of constant features, standardisation)

        pca = PCA(n_components=min(2, *z.shape), svd_solver='full').fit(z)
        scores = pca.transform(z)

        n_axes = min(2, scores.shape[1])
        axes_names = [f'PC{i+1}' for i in range(n_axes)]

        table = pd.DataFrame(pca.components_[:n_axes].T,
                             columns=axes_names, index=clean.columns)
        table.index.name = 'feature'
        table = table.reset_index()
        table.insert(0, 'feature_set', name)

        loadings.append(table)

        # Visualisation
        if scores.shape[1] >= 2:
            ax.scatter(scores[:, 0], scores[:, 1], s=10, alpha=.5)
            ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
            ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')

        else:
            ax.text(.5, .5, 'Only one component available', ha='center')

        ax.set_title(name.capitalize())

    fig.suptitle('PCA comparison: one point per game')
    fig.tight_layout()
    fig.savefig(out / 'pca_comparison.png', dpi=180)

    plt.close(fig)
    pd.concat(loadings, ignore_index=True).to_csv(
        support / 'pca_loadings.csv', index=False)

    # =========================
    # Ridge Regression - looking at network feature redundancy

    results = []

    for col in sets['network']:
        
        y = sets['network'][col]
        valid = y.notna()

        if valid.sum() < 20 or y[valid].nunique() < 2:
            # skips if fewer than 20 observations (heuristic min.) or no variation
            continue

        cv = KFold(5, shuffle=True, random_state=SEED)
        model = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), Ridge(alpha=10)) # fixed exploratory regularisation strength

        # five-fold cross-validation - newtork features for unseen games not just fitting existing data
        pred = cross_val_predict(model, sets['game'].loc[valid], y[valid], cv=cv)
        
        results.append({'network_feature': col, 'n': valid.sum(), 'oof_r2': r2_score(y[valid], pred)})

    pd.DataFrame(results, columns=['network_feature', 'n', 'oof_r2']).sort_values('oof_r2', ascending=False).to_csv(out / 'network_redundancy.csv', index=False)

    print(f'Main results: {out}\nSupporting data: {support}')


if __name__ == '__main__':
    main()
