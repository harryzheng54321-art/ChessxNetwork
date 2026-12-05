import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score, f1_score
from analysis_utils import (MIN_GAMES, SEED, preprocess, load_players, analysis_dirs)


def choose_splits(X, y, df):

    # Groups tournaments - because similar conditions, form etc.
    for grouping in ['tournament', 'game_id']:

        groups = df[grouping].to_numpy()

        if grouping == 'tournament' and df.tournament.str.contains(r'^\? \| \?').any():
            continue

        #Stratified group k-fold
        for n in range(min(5, len(np.unique(groups))), 1, -1):

            for seed in range(SEED, SEED+5):
                cv = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)

                splits = list(cv.split(X, y, groups))

                # So every eligible player appears in every training set (to not ask classifier to recognise a player hasn't encountered before)
                if all(set(y[train]) == set(y) for train, test in splits):
                    return grouping, splits
                
    raise ValueError('Unable to create grouped CV with all classes represented in training')


def main():

    out, support = analysis_dirs('classification')

    df = load_players()
    # player dataset

    counts = df.player.value_counts()
    keep = counts[counts >= MIN_GAMES].index # only eligible

    df = df[df.player.isin(keep)].reset_index(drop=True)

    y = df.player.to_numpy() # target variable

    classes = sorted(set(y))

    if len(classes) < 2:
        raise ValueError('Need at least two eligible players')
    
    conventional = df.filter(regex=r'^game__')
    network = df.filter(regex=r'^net__')
    sets = {'game': conventional, 'network': network, 'combined': conventional.join(network)}
    #=====================
    # Saving/validating splits
    grouping, splits = choose_splits(sets['combined'], y, df) # from first function

    print(f'Validation: {grouping}, {len(splits)} folds, {len(classes)} players')

    for tr, te in splits:
        assert not set(df.game_id.iloc[tr]) & set(df.game_id.iloc[te]) # so game doesn't appear in both training and testing

    assignments = df[['game_id', 'player', 'colour', 'tournament']].copy()
    assignments['fold'] = -1

    for fold, (tr, te) in enumerate(splits):
        assignments.loc[te, 'fold'] = fold
    # so generates split once and uses for both models

    # ====================
    # Logistic Regression and RF
    results = []

    models = {
        'logistic': lambda: LogisticRegression(C=1., max_iter=3000, class_weight='balanced'), # greater training weight to less represented players
        'random_forest': lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                                        class_weight='balanced_subsample', random_state=SEED, n_jobs=-1),
    }

    # Dummy baseline - most common player
    experiments = [('baseline', 'dummy', np.zeros((len(df), 1)), lambda: DummyClassifier(strategy='prior'))]

    for name, X in sets.items():

        for model_name, factory in models.items():
            experiments.append((name, model_name, X, factory))

    for name, model_name, X, factory in experiments:
        # Training and testing models

        pred = np.empty(len(y), dtype=object)

        for tr, te in splits:

            if model_name == 'dummy':
                model = factory().fit(X[tr], y[tr])
                pred[te] = model.predict(X[te])

            else:
                model = make_pipeline(preprocess(), factory())
                model.fit(X.iloc[tr], y[tr])
                pred[te] = model.predict(X.iloc[te])

        # OOF predictions
        pred = pred.astype(str)
        key = f'{name}_{model_name}'
        assignments[key] = pred

        # EDvaluating performance
        results.append(dict(feature_set=name, model=model_name, n_players=len(classes),
                            n_observations=len(y), split_group=grouping, folds=len(splits),
                            
                            balanced_accuracy=balanced_accuracy_score(y, pred),

                            macro_f1=f1_score(y, pred, labels=classes, average='macro', zero_division=0),
                            chance_balanced_accuracy=1/len(classes)))
        
    table = pd.DataFrame(results)

    table.sort_values('balanced_accuracy', ascending=False).to_csv(
        out / 'classification_results.csv', index=False)
    assignments.to_csv(support / 'out_of_fold_predictions.csv', index=False)

    # Visualisation
    scores = table[table.feature_set != 'baseline'].pivot(
        index='feature_set', columns='model', values='balanced_accuracy')
    scores = scores.reindex(['game', 'network', 'combined'])

    ax = scores.plot.bar(figsize=(8, 5), rot=0)

    ax.axhline(1 / len(classes), linestyle='--', color='grey', label='Uniform chance')
    ax.axhline(table.loc[table.model == 'dummy', 'balanced_accuracy'].iloc[0],
               linestyle=':', color='black', label='Dummy baseline')
    
    ax.set_ylabel('Balanced accuracy')
    ax.set_xlabel('Feature set')
    ax.set_ylim(0, min(1, max(scores.max().max(), 1 / len(classes),
                              table.loc[table.model == 'dummy', 'balanced_accuracy'].iloc[0]) * 1.25))
    ax.set_title(f'Player identification ({len(classes)} players; {grouping}-grouped CV)')
    ax.legend()

    plt.tight_layout()
    plt.savefig(out / 'classification_comparison.png', dpi=180)
    plt.close()

    print(table.to_string(index=False))
    print(f'Main results: {out}\nSupporting data: {support}')


if __name__ == '__main__':
    main()
